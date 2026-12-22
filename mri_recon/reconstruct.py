"""Reconstruction of Siemens TWIX and raw HDF5 k-space into NIfTI."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import mapvbvd
import numpy as np
import nibabel as nib
from .progress import pbar

from .h5_io import (
    load_cc_h5, cc_canonical_affine,
    h5_kspace_format, load_fastmri_h5, fastmri_axial_affine,
    fastmri_canonical_affine, read_fastmri_meta, detect_pe_undersampling,
    load_fastmri_prostate_dwi_h5, load_fastmri_prostate_t2_h5,
)

from .cs_cartesian import sigpy_available, bart_available, cs_l1wavelet_recon_3d
from .mp2rage import robust_uni, uni_terms, uni_from_terms, to_uni_scale
from .adc_edge import read_kspace_edge_trimmed
from .utils import (
    is_space_sequence, is_tof_sequence, load_coil_correction_factors, coil_correction_vector,
    apply_coil_correction, load_image_scale_factors,
    detect_raw_filter, apply_raw_filter, acs_bias_map, n4_bias_correct, n4_bias_field,
    grappa_recon_volume_3d,
    detect_protocol_params, detect_grappa_factor, detect_pat_factors, detect_cs_protocol, cs_calib_width,
    detect_tof_slab_overlap, get_voxel_spacing_from_twix,
    # 3D / MPRAGE
    get_affine_from_twix, get_tof_slab_affines, ifft_readout, kspace_to_image_3d,
    pocs_partial_fourier,
    grappa_recon_slice,
    get_affine_from_twix_2d, interleave_segments, reorder_slices_interleaved,
    reconstruct_2d_rss, grappa_recon_slice_tse,
)


def _detect_sequence_type(twix):
    """Return 'tof' (Par+Sli, or Par-only fl_tof), 'tse' (Sli only), or '3d'
    (Par only) from squeezed dims.

    A single-slab TOF squeezes its Sli dim away and is Par-only like an
    MPRAGE; it is recognised from the sequence binary instead so it still
    takes the slab pipeline (lPartitions grid, oversampling crop, slab affine).
    """
    dims = list(twix.image.sqzDims)
    has_par = 'Par' in dims
    has_sli = 'Sli' in dims
    if has_par and has_sli:
        return 'tof'   # multi-slab 3D (e.g. TOF angiography)
    if has_sli:
        return 'tse'
    if has_par:
        return 'tof' if is_tof_sequence(twix) else '3d'
    raise RuntimeError(f"Cannot determine sequence type from dims {dims}")


def _run_grappa(kspace, calib, grappa_factor, use_cpu, recon_fn, label='item', device_id=0):
    """
    Sequential GRAPPA reconstruction over the last axis of kspace.
    Each slice is reconstructed on `device_id` (ignored when use_cpu=True).
    """
    n, n_cal = kspace.shape[-1], calib.shape[-1]
    recon = np.zeros_like(kspace, dtype=np.complex64)
    bar = pbar(range(n), desc=f"  GRAPPA [{label}]", unit=label.lower())
    for i in bar:
        cal_i = 0 if n_cal == 1 else (i if n_cal == n else int(i * n_cal / n))
        try:
            recon[..., i] = recon_fn(kspace[..., i], calib[..., cal_i],
                                     grappa_factor, use_cpu, device_id)
        except Exception as e:
            bar.write(f"  Warning: GRAPPA failed for {label} {i} ({e}). Keeping raw.")
            recon[..., i] = kspace[..., i]
    return recon


def _acquired_support_mask(kspace):
    """(Lin, Par) boolean support of the acquired k-space for a (Col, Lin, Cha,
    Par) volume: for each partition, the Lin range spanned by sampled lines.

    With elliptical scanning the outer Lin-Par corners are never acquired;
    GRAPPA kernels straddling that boundary extrapolate non-zero lines outside
    it.  Siemens leaves unacquired lines at zero, so we mask them after GRAPPA.
    """
    sampled = np.abs(kspace).sum(axis=(0, 2)) > 0      # (Lin, Par)
    mask = np.zeros_like(sampled)
    for p in range(sampled.shape[1]):
        idx = np.flatnonzero(sampled[:, p])
        if idx.size:
            mask[idx[0]:idx[-1] + 1, p] = True
    # 2D PAT (acceleration along Par too): partitions with no acquired line
    # are GRAPPA-filled; give them the union of the nearest sampled
    # neighbours' support so they are not zeroed as "unacquired".
    has = np.flatnonzero(mask.any(axis=0))
    if has.size and has.size < mask.shape[1]:
        for p in np.flatnonzero(~mask.any(axis=0)):
            lo = has[has < p]
            hi = has[has > p]
            if lo.size and hi.size:
                mask[:, p] = mask[:, lo[-1]] | mask[:, hi[0]]
            else:
                mask[:, p] = mask[:, lo[-1] if lo.size else hi[0]]
    return mask


def _splice_measured_acs(recon, calib, kspace, twix, vol_label='volume'):
    """Overwrite the GRAPPA-completed (Col, Lin, Cha, Par) k-space with the
    measured refscan lines wherever the ACS block was actually acquired.

    With ucRefScanMode=2 (integrated ACS) every line of the ACS block is
    measured, but only 1-in-R of them re-appears as image lines; the rest
    would otherwise stay GRAPPA-synthesised.  ICE keeps the measured data,
    and the synthesis error at those low-ky lines shows up as anatomy-locked
    ghost arcs.  Returns (recon, acs_support) where acs_support is the
    (Lin, Par) footprint of the spliced lines (or None if nothing spliced).

    The splice is verified first: lines present in both grids must agree, so
    a mis-registered GRAPPA output or ACS offset can never be spliced in.
    """
    if calib is None or calib.ndim != 4 or recon.ndim != 4:
        return recon, None
    if calib.shape[0] != recon.shape[0] or calib.shape[2] != recon.shape[2]:
        return recon, None
    try:
        off = int(np.atleast_1d(twix.refscan.skipLin)[0]) \
            - int(np.atleast_1d(getattr(twix.image, 'skipLin', 0))[0])
    except Exception:
        return recon, None
    n_lin, c_lin = recon.shape[1], calib.shape[1]
    n_par, c_par = recon.shape[3], calib.shape[3]
    if c_par == n_par:
        poff = 0
    else:
        # 3-D ACS block (2D PAT, e.g. 60x60 of a 5x5 GRE): locate it along
        # Par from the refscan's skipPar (mapVBVD trims leading empty
        # partitions of non-image scans).
        try:
            poff = int(np.atleast_1d(twix.refscan.skipPar)[0]) \
                - int(np.atleast_1d(getattr(twix.image, 'skipPar', 0))[0])
        except Exception:
            return recon, None
        if poff < 0 or poff + c_par > n_par:
            return recon, None
    if off < 0 or off + c_lin > n_lin:
        return recon, None
    # Verify alignment before touching anything: on lines acquired in BOTH
    # the image scan and the refscan the data is identical, so the GRAPPA
    # output (with acquired lines re-imposed) must match calib there.
    ov = recon[:, off:off + c_lin, :, poff:poff + c_par]   # (Col, cLin, Cha, cPar)
    both = (np.abs(kspace[:, off:off + c_lin, :, poff:poff + c_par]).sum(axis=(0, 2)) > 0) \
        & (np.abs(calib).sum(axis=(0, 2)) > 0)
    if not both.any():
        return recon, None
    li, pi = np.nonzero(both)
    a = ov[:, li, :, pi]
    b = calib[:, li, :, pi]
    rel = np.sqrt(float((np.abs(a - b) ** 2).sum())
                  / max(float((np.abs(b) ** 2).sum()), 1e-30))
    if rel > 0.05:
        print(f"  Warning: measured-ACS splice skipped — overlap mismatch "
              f"(rel err {rel:.3f}) at Lin offset {off}"
              + (f", Par offset {poff}" if poff else "") + f" [{vol_label}]")
        return recon, None
    nz = np.abs(calib).sum(axis=(0, 2)) > 0              # (cLin, cPar)
    li, pi = np.nonzero(nz)
    recon[:, off + li, :, poff + pi] = calib[:, li, :, pi]
    sup = np.zeros(recon.shape[1::2], dtype=bool)        # (Lin, Par)
    sup[off + li, poff + pi] = True
    print(f"  Measured ACS: spliced {int(nz.sum())} (Lin,Par) refscan lines "
          f"at Lin [{off}:{off + c_lin}]"
          + (f" x Par [{poff}:{poff + c_par}]" if c_par != n_par else "")
          + f" [{vol_label}]")
    return recon, sup


def _rawcorr_line_mask(twix_obj, dims):
    """Boolean mask over the non-(Col, Cha) squeezed dims of *twix_obj* marking
    lines whose MDH has the RAWDATACORRECTION eval-info flag (bit 10).

    Siemens acquires the k-space centre at reduced receiver gain and flags
    those lines; ICE restores them by multiplying with
    dFFTScale * (dRawDataCorrectionFactorRe + i*Im).  Only flagged lines must
    be scaled -- scaling everything leaves the centre ~8x too weak relative to
    the rest and yields an edge-enhanced, wrong-contrast image.
    """
    flag = np.asarray(getattr(twix_obj, 'IsRawDataCorrect', None))
    if flag is None or flag.ndim == 0 or not flag.any():
        return None
    line_dims = [d for d in dims if d not in ('Col', 'Cha')]
    shape = []
    idx = []
    for d in line_dims:
        v = np.asarray(getattr(twix_obj, d)).astype(int)
        if d == 'Seg' and getattr(twix_obj, 'flagIgnoreSeg', False):
            v = np.zeros_like(v)
        skip = int(getattr(twix_obj, 'skip' + d, 0) or 0)
        v = v - skip
        idx.append(v[flag])
        shape.append(int(v.max()) + 1)
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(idx)] = True
    return mask


def _apply_cha_correction(raw, dims, cha_vec, twix_obj=None):
    """Apply the Siemens per-channel scalings to k-space *raw* (layout *dims*).

    cha_vec: ``{'fft': float32[n_cha], 'gain': complex64[n_cha]}`` from
    :func:`coil_correction_vector`.  Every line is multiplied by ``fft``
    (ChannelScaling); lines flagged RAWDATACORRECTION in the MDH are
    additionally multiplied by ``gain`` (dynamic gain switch compensation).
    With *twix_obj* None no MDH flags are available and only ``fft`` is applied.
    No-op when cha_vec is None.
    """
    if cha_vec is None:
        return raw
    dims = list(dims)
    cha = dims.index('Cha')
    fft = np.asarray(cha_vec['fft'], dtype=np.float32)
    gain = np.asarray(cha_vec['gain'], dtype=np.complex64)
    if raw.shape[cha] != len(fft):
        raise ValueError(f"coil correction has {len(fft)} channels but k-space "
                         f"has {raw.shape[cha]} on axis {cha}")
    vshape = [1] * raw.ndim
    vshape[cha] = len(fft)
    out = np.array(raw, dtype=np.complex64, copy=True)
    out *= fft.reshape(vshape)
    mask = _rawcorr_line_mask(twix_obj, dims) if twix_obj is not None else None
    if mask is None:
        print("  raw-data correction: dFFTScale applied to all lines; no "
              "RAWDATACORRECTION-flagged lines to gain-correct.")
        return out
    # Embed the line mask into raw's layout (singleton Col/Cha axes).
    m_b = np.zeros([1 if d in ('Col', 'Cha') else raw.shape[i]
                    for i, d in enumerate(dims)], dtype=bool)
    line_axes = [i for i, d in enumerate(dims) if d not in ('Col', 'Cha')]
    sl = tuple(slice(0, min(mask.shape[j], m_b.shape[ax]))
               for j, ax in enumerate(line_axes))
    view = mask[sl]
    m_b[tuple(sl[line_axes.index(i)] if i in line_axes else slice(None)
              for i in range(raw.ndim))] = view.reshape(
        [view.shape[line_axes.index(i)] if i in line_axes else 1
         for i in range(raw.ndim)])
    sel = np.broadcast_to(m_b, out.shape)
    print(f"  raw-data correction: dFFTScale on all lines; gain factor on "
          f"{int(m_b.sum())} RAWDATACORRECTION-flagged lines.")
    out[sel] = (out * gain.reshape(vshape))[sel]
    return out


def _resolve_cha_correction(twix, input_file, correction_factor):
    """Decide whether to apply the Siemens per-channel raw-data correction
    (dFFTScale * (dRawDataCorrectionFactorRe + i*Im)) and load it.

    correction_factor: None = auto (ON for SPACE, OFF otherwise),
                       True/False = force.
    Returns a complex64 vector (one entry per channel) or None.
    """
    is_space = is_space_sequence(twix)
    if correction_factor is None:
        correction_factor = is_space
        why = 'auto: SPACE sequence' if is_space else 'auto: not SPACE'
    else:
        why = 'forced by flag'
    if not correction_factor:
        print(f"Raw-data correction factor: OFF ({why})")
        return None
    fac = load_coil_correction_factors(input_file)
    if fac is None:
        print(f"Raw-data correction factor: requested ({why}) but no "
              "CoilSelectInfo block found in header -- skipping.")
        return None
    vec = coil_correction_vector(fac)
    g = np.abs(vec['gain'])
    print(f"Raw-data correction factor: ON ({why}); {len(g)} channels; "
          f"dFFTScale {vec['fft'].min():.3f}-{vec['fft'].max():.3f} (all lines), "
          f"|Re+iIm| {g.min():.3f}-{g.max():.3f} phase "
          f"{np.degrees(np.angle(vec['gain'])).min():.1f}-"
          f"{np.degrees(np.angle(vec['gain'])).max():.1f} deg (flagged lines)")
    return vec


def _read_raw(twix_obj, adc_edge_trim=0):
    """``twix_obj['']``, optionally with the first/last ``adc_edge_trim`` ADC
    samples of every readout zeroed on the raw oversampled data before
    mapVBVD's oversampling removal (see mri_recon.adc_edge)."""
    if adc_edge_trim:
        return read_kspace_edge_trimmed(twix_obj, adc_edge_trim)
    return twix_obj['']


def _load_kspace(twix_obj, dims_order, cha_vec=None, adc_edge_trim=0):
    """Squeeze and transpose raw k-space to the requested dim order.

    If the data contains an 'Eco' (echo) or 'Set' (MP2RAGE inversion) dimension
    that is not in *dims_order*, it is moved to the front and the function
    returns a list of arrays, one per entry, each shaped according to
    *dims_order*.  Otherwise a single array is returned.

    If 'Seg' is present but not in *dims_order* (e.g. 3D SPACE with 100+ segments),
    flagIgnoreSeg is set before reading so mapvbvd places each ADC line at its
    correct (Lin, Par) slot with Seg=0.  The output is allocated at Seg=1 instead
    of Seg=N, avoiding OOM for large segment counts.  This is equivalent to summing
    for non-overlapping segment k-space (TSE / SPACE).
    """
    twix_obj.squeeze = True
    if 'Seg' not in dims_order and 'Seg' in twix_obj.sqzDims:
        n_seg = int(twix_obj.NSeg)
        twix_obj.flagIgnoreSeg = True
        print(f"  Seg: streaming {n_seg} segments into k-space during read (no OOM).")
    raw = _read_raw(twix_obj, adc_edge_trim)
    dims = list(twix_obj.sqzDims)
    raw = _apply_cha_correction(raw, dims, cha_vec, twix_obj)

    # Handle extra dims not present in the requested order (Eco or Set).
    # Priority: Eco first, then Set.
    for extra_dim in ('Eco', 'Set'):
        if extra_dim in dims and extra_dim not in dims_order:
            extra_idx = dims.index(extra_dim)
            raw_extra_first = np.moveaxis(raw, extra_idx, 0)
            dims_no_extra = [d for d in dims if d != extra_dim]
            perm = [dims_no_extra.index(d) for d in dims_order]
            n_extra = raw_extra_first.shape[0]
            return [raw_extra_first[i].transpose(*perm) for i in range(n_extra)]

    return raw.transpose(*[dims.index(d) for d in dims_order])

_OOM_ATTEMPTS = 40
_OOM_WAIT_S = 30


def _is_cuda_oom(e):
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', ())
    return isinstance(e, oom_cls) or 'out of memory' in str(e).lower()


def _run_with_gpu_retry(fn, label, attempts=_OOM_ATTEMPTS, wait=_OOM_WAIT_S):
    """Call ``fn()``; on CUDA OOM free the cache, wait ``wait`` s and retry, up
    to ``attempts`` times (20 min by default).  Other exceptions, and the last
    OOM, propagate."""
    for k in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            if not _is_cuda_oom(e) or k == attempts:
                raise
            torch.cuda.empty_cache()
            print(f"    {label}: CUDA out of memory (attempt {k}/{attempts}); "
                  f"waiting {wait} s for GPU memory...", flush=True)
            time.sleep(wait)


def _warmup_torch_linalg(device_id=None):
    """torch.linalg functions bind lazily on first use; a first call racing
    between two threads raises "lazy wrapper should be called at most once"
    (pytorch#90613) and costs that thread its GRAPPA solve.  Trigger the
    binding (and the per-device cuSOLVER init) once before threading."""
    try:
        dev = f'cuda:{device_id}' if device_id is not None \
            and torch.cuda.is_available() else 'cpu'
        eye = torch.eye(2, device=dev)
        torch.linalg.pinv(eye)
        torch.linalg.lstsq(eye, eye)
        torch.linalg.solve(eye, eye)
    except Exception as e:
        print(f"  Warning: torch.linalg warm-up failed ({e}); continuing.")


def _norm_nifti(data):
    """Scale to [0, 255] uint8 range."""
    mx = data.max()
    return np.round(data / mx * 255) if mx > 0 else data


_INT_TARGET_P999 = 4000.0


def _autoint_fix(scaled, cell, label=''):
    """Rescale a degenerate 'siemens'-scaled volume into a normal int16 range.

    Share one scale across volumes when the scanner scale is outside int16 range.
    """
    if 'factor' not in cell:
        nz = scaled[scaled > 0]
        p = float(np.percentile(nz, 99.9)) if nz.size else 0.0
        if p > 0 and (p < 200.0 or p > 32767.0):
            cell['factor'] = _INT_TARGET_P999 / p
            print(f"  Intensity: siemens scaling degenerate for this protocol "
                  f"(p99.9={p:.4g}); auto-rescaling x{cell['factor']:.4g} to a "
                  f"~12-bit range (same factor for all outputs of this scan)"
                  f"{f' [{label}]' if label else ''}.")
        else:
            cell['factor'] = 1.0
    return scaled * cell['factor']


def reconstruct(input_file, output_file, *, grappa_factor=None, no_grappa=False,
                grappa_par=None, use_cpu=False, skip_reorder=False,
                echo_combine='separate', gpu_ids=None, tof_overlap=None,
                no_stack=False, keep_slabs=False,
                cs_lamda=0.005, cs_iters=60, cs_calib_width=24,
                cs_espirit_crop=0.95, cs_coil_combine='sense',
                correction_factor=None, intensity='siemens',
                raw_filter=None, bias_correct='none',
                uni_denoise=True, uni_reg='auto', mp2rage_all=False,
                pf_mode='pocs', adc_edge_trim=0):
    """Reconstruct a TWIX .dat or raw k-space .h5 file and write NIfTI.

    gpu_ids: list of CUDA device ids to use (e.g. [0, 1]).  None = auto-detect all.
    echo_combine: how to handle multi-echo data ('separate', 'magnitude', or 'sos').
    uni_denoise: MP2RAGE only - also write the background-denoised UNI
        (``_UNI_DEN``, O'Brien robust combination, same as the ``dm`` tool).
    uni_reg: its noise regularisation factor ('auto' = knee search, or a number).
    mp2rage_all: MP2RAGE only - also write INV1, INV2 and the plain UNI.  By
        default only ``_UNI_DEN`` is written (all of them when uni_denoise is
        off, since there would be nothing else to write).
    adc_edge_trim: TWIX only - zero this many ADC samples at each end of
        every readout (image data and refscan) on the raw oversampled data,
        before oversampling removal. Zero disables trimming.
    """
    input_file, output_file = os.fspath(input_file), os.fspath(output_file)
    if not input_file.lower().endswith(('.dat', '.h5')):
        raise ValueError("Input must be a .dat or .h5 file.")
    if not output_file.endswith(('.nii', '.nii.gz')):
        raise ValueError("Output must end in .nii or .nii.gz.")
    if grappa_factor is not None and grappa_factor < 2:
        raise ValueError("GRAPPA acceleration must be at least 2.")
    if not os.path.isfile(input_file):
        raise FileNotFoundError(input_file)
    out_dir = os.path.dirname(os.path.abspath(output_file))
    if not os.path.isdir(out_dir):
        # Fail before loading/GRAPPA (minutes) rather than at the final save.
        raise FileNotFoundError(f"Output directory does not exist: {out_dir}")
    print(f"Reading {input_file}...")
    is_h5 = input_file.lower().endswith('.h5')
    if use_cpu:
        gpu_ids = None
    elif gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count()))
    elif any(i < 0 or i >= torch.cuda.device_count() for i in gpu_ids):
        raise ValueError("CUDA device unavailable. Use --cpu or choose a valid GPU.")
    use_cpu = not gpu_ids
    print(f"Using GPU(s): {gpu_ids}" if gpu_ids else "Running on CPU.")
    if bias_correct == "n4" and not is_h5:
        try:
            import SimpleITK  # noqa: F401
        except ImportError as exc:
            raise ImportError("Install SimpleITK for --bias-correct n4.") from exc
    if is_h5:
        layout = h5_kspace_format(input_file)
        if layout == 'fastmri_prostate_dwi':
            return _reconstruct_fastmri_prostate_dwi(input_file, output_file)
        if layout == 'fastmri_prostate_t2':
            return _reconstruct_fastmri_prostate_t2(input_file, output_file)
        if layout == 'cc359':
            return _reconstruct_h5(input_file, output_file, use_cpu, gpu_ids)
        return _reconstruct_fastmri(input_file, output_file, grappa_factor,
                                    no_grappa, use_cpu, gpu_ids)

    caipi_delta = 0
    twix = mapvbvd.mapVBVD(input_file)
    if isinstance(twix, list):
        twix = twix[-1]

    twix.image.squeeze = True
    seq_type = _detect_sequence_type(twix)
    print(f"Sequence type: {seq_type.upper()}"
          + (" (SPACE)" if is_space_sequence(twix) else ""))
    cha_vec = _resolve_cha_correction(twix, input_file, correction_factor)
    # Siemens raw-data (k-space apodization) filter: None = follow header.
    raw_filter_slope = 0
    rf = detect_raw_filter(twix)
    if raw_filter is False:
        print("Raw-data filter: OFF (--no-raw-filter).")
    elif rf['on'] and rf['slope_256'] > 0:
        raw_filter_slope = rf['slope_256']
        print(f"Raw-data filter: ON (header sRawFilter, slope_256="
              f"{raw_filter_slope}); raised-cosine edge taper on Col/Lin/Par.")
    elif raw_filter:
        raw_filter_slope = 48
        print("Raw-data filter: ON (forced; header has none) slope_256=48.")
    else:
        print("Raw-data filter: not enabled in header; skipping.")
    proto = detect_protocol_params(twix)
    acs_lines = proto['acs_lines'] or 24
    print(f"ACS lines: {acs_lines}" + (f"  |  PF: {proto['slice_pf']}" if proto['slice_pf'] else ""))

    cs_acq = detect_cs_protocol(twix)
    if cs_acq:
        rl = cs_acq['ref_lines']
        print(f"Compressed-sensing acquisition detected (Siemens CS, "
              f"R={cs_acq['accel']:g}; centre R={cs_acq['center']}, "
              f"periphery R={cs_acq['periph']}; refscan {rl[0]}x{rl[1]} lines). "
              f"GRAPPA is skipped: the acquired variable-density k-space is "
              f"reconstructed with iterative L1-wavelet CS on its own sampling mask.")
        if seq_type in ('tse', 'tof'):
            raise RuntimeError("CS acquisitions are supported for the 3D "
                               "(MPRAGE/SPACE) path only.")
        no_grappa, grappa_factor = True, 1

    if no_grappa:
        grappa_factor = 1
    elif grappa_factor is None:
        det = detect_grappa_factor(twix.image)
        if det == 1 and 'refscan' not in twix:
            # PAT off: every line acquired and nothing to calibrate on.
            print("Fully sampled k-space (no line gaps) and no refscan: "
                  "GRAPPA disabled.")
            no_grappa, grappa_factor = True, 1
        else:
            grappa_factor = det if (det and det > 1) else 2
            print(f"GRAPPA R={grappa_factor} ({'auto-detected' if det and det > 1 else 'default'})")
    # 2D PAT: acceleration along the partition axis as well.
    if not no_grappa:
        pat = detect_pat_factors(twix)
        if grappa_par is None:
            grappa_par = pat['par']
        caipi_delta = pat['delta'] if grappa_par > 1 else 0
        if grappa_par > 1 and seq_type != '3d':
            raise RuntimeError(
                "Acceleration along the partition axis (2D PAT, "
                f"R={grappa_factor}x{grappa_par}) is implemented for the 3D "
                f"(MPRAGE/SPACE/GRE) pipeline only; this {seq_type.upper()} "
                "sequence cannot be reconstructed with per-slice GRAPPA.")
        if grappa_par > 1:
            print(f"3D scan, acceleration on both phase-encode axes: R = {grappa_factor} (phase) x {grappa_par} (partition)"
                  + (f", CAIPIRINHA shift {caipi_delta}" if caipi_delta else "")
                  + f"  ->  whole-volume 3D GRAPPA (R_total={grappa_factor * grappa_par})")

    grappa_par = int(grappa_par or 1)
    if bias_correct == 'acs' and seq_type == 'tof':
        raise ValueError("--bias-correct acs is not available for TOF (slab) "
                         "reconstructions; use --bias-correct n4.")
    if bias_correct != 'none' and seq_type == 'tse':
        print(f"Note: --bias-correct {bias_correct} applies to 3D/TOF outputs "
              f"only; ignored for this 2D acquisition.")
    if no_stack and seq_type != 'tof':
        print(f"Note: --no-stack only affects multi-slab TOF stacking; this "
              f"{seq_type.upper()} sequence has no combined volume to skip.")

    cs_opts = None
    if cs_acq:
        if not (sigpy_available() or (cs_coil_combine == "sense" and bart_available())):
            raise RuntimeError("Install SigPy for this CS reconstruction, or use BART with SENSE.")
        cs_opts = dict(lamda=cs_lamda, iters=cs_iters, calib_width=cs_calib_width,
                       espirit_crop=cs_espirit_crop, coil_combine=cs_coil_combine)

    kw = dict(grappa_factor=grappa_factor, no_grappa=no_grappa, use_cpu=use_cpu,
              gpu_ids=gpu_ids, cha_vec=cha_vec, adc_edge_trim=adc_edge_trim)
    if seq_type == 'tse':
        return _reconstruct_tse(twix, output_file, **kw, skip_reorder=skip_reorder)
    kw.update(intensity=intensity, input_file=input_file, pf_mode=pf_mode,
              bias_correct=bias_correct)
    if seq_type == 'tof':
        return _reconstruct_tof(twix, output_file, **kw, tof_overlap=tof_overlap,
                                no_stack=no_stack, keep_slabs=keep_slabs)
    _reconstruct_3d(twix, output_file, **kw, grappa_par=grappa_par,
                    caipi_delta=caipi_delta, raw_filter_slope=raw_filter_slope,
                    echo_combine=echo_combine, cs_opts=cs_opts, cs_acq=cs_acq,
                    uni_denoise=uni_denoise, uni_reg=uni_reg, mp2rage_all=mp2rage_all)


def _reconstruct_tof(twix, output_file, grappa_factor, no_grappa, use_cpu,
                     gpu_ids=None, tof_overlap=None, no_stack=False,
                     keep_slabs=False, cha_vec=None,
                     intensity='norm255', input_file=None, pf_mode='pocs',
                     bias_correct='none', adc_edge_trim=0):
    """
    Reconstruct a multi-slab 3D acquisition (e.g. TOF angiography).

    The raw k-space has dims ['Col', 'Cha', 'Lin', 'Par', 'Sli'] where 'Sli'
    indexes the slab and 'Par' indexes the partition within each slab.
    Each slab is reconstructed independently via the 3D GRAPPA pipeline and
    saved as <stem>_slab01.nii.gz, <stem>_slab02.nii.gz, …

    When multiple GPUs are available slabs are processed in parallel:
    slab i → gpu_ids[i % len(gpu_ids)].
    """
    twix.image.squeeze = True
    # Collapse segmented data while reading to avoid allocating an extra axis.
    if 'Seg' in twix.image.sqzDims:
        print(f"  Seg: streaming {int(twix.image.NSeg)} segments into k-space during read (no OOM).")
        twix.image.flagIgnoreSeg = True
    raw = _read_raw(twix.image, adc_edge_trim)
    dims = list(twix.image.sqzDims)
    raw = _apply_cha_correction(raw, dims, cha_vec, twix.image)
    print(f"  dims={dims}  shape={raw.shape}")

    # A 1-slab TOF has no Sli dim (mapVBVD squeezes it); treat it as one slab.
    n_slabs = raw.shape[dims.index('Sli')] if 'Sli' in dims else 1
    print(f"Multi-slab TOF: {n_slabs} slab(s) detected.")

    stem = output_file.removesuffix('.gz').removesuffix('.nii')

    if tof_overlap is None:
        tof_overlap = detect_tof_slab_overlap(twix)
        print(f"Slab overlap: {tof_overlap} slice(s) between adjacent slabs (auto-detected)")

    # Slab geometry: k-space partition grid, slice-oversampling crop and
    # per-slab affines.  The acquired partitions live on an lPartitions-wide
    # grid (NImagePar * (1 + sliceOversampling)); the FFT must run on that
    # grid and the image then be cropped to the central NImagePar slices —
    # FFT-ing the compacted mapVBVD Par axis directly mislabels the slice
    # spacing by lPartitions/nPar.
    my = twix.hdr.get("MeasYaps", {})
    try:
        par_grid = int(float(my.get(('sKSpace', 'lPartitions'), 0) or 0))
    except Exception:
        par_grid = 0
    try:
        n_img_par = int(twix.hdr.Config.NImagePar)
        t_cols = int(twix.hdr.Config.NImageCols)
        t_lins = int(twix.hdr.Config.NImageLins)
    except Exception:
        n_img_par = t_cols = t_lins = 0
    par_crop = None
    if par_grid and n_img_par and par_grid > n_img_par:
        lo = (par_grid - n_img_par) // 2
        par_crop = (lo, lo + n_img_par)
        print(f"Partition grid: {par_grid} (slice oversampling) → keeping central "
              f"{n_img_par} slices [{lo}:{lo + n_img_par}]")
    else:
        par_grid = None

    slab_affines = {}
    if t_cols and t_lins and n_img_par:
        try:
            slab_affines = get_tof_slab_affines(twix, (t_cols, t_lins, n_img_par))
            for s, a in sorted(slab_affines.items()):
                print(f"  slab Sli={s}: affine origin {np.round(a[:3, 3], 3)}")
        except Exception as e:
            print(f"Warning: per-slab affines unavailable ({e}); "
                  f"falling back to the shared first-mdb affine.")
            slab_affines = {}

    if n_slabs > 1 and tof_overlap >= (n_img_par or raw.shape[dims.index('Par')]):
        raise ValueError("TOF overlap must be smaller than the slab thickness in slices.")

    # Load calibration once (shared across slabs).
    ref_raw, ref_dims = None, []
    if not no_grappa:
        if 'refscan' not in twix:
            raise RuntimeError("No refscan found — cannot run GRAPPA.")
        print("Loading calibration (refscan)...")
        twix.refscan.squeeze = True
        if 'Seg' in twix.refscan.sqzDims:
            twix.refscan.flagIgnoreSeg = True
        ref_raw  = _read_raw(twix.refscan, adc_edge_trim)
        ref_dims = list(twix.refscan.sqzDims)
        ref_raw  = _apply_cha_correction(ref_raw, ref_dims, cha_vec, twix.refscan)

    # Pre-extract all slabs into independent numpy arrays before threading so
    # threads never share the same mutable raw buffer view.
    print("Pre-extracting slab k-spaces...")
    slab_kspaces, slab_calibs = _extract_tof_slabs(raw, dims, ref_raw, ref_dims)
    del raw, ref_raw  # free raw buffers before launching threads

    # Parallel dispatch uses one thread per slab, each pinned to a GPU.
    n_parallel = min(n_slabs, len(gpu_ids)) if gpu_ids and len(gpu_ids) > 1 and n_slabs > 1 else 1

    def _process_slab(slab_i, gpu_id):
        label = f"slab{slab_i + 1:02d}"
        print(f"\nSlab {slab_i + 1}/{n_slabs}")
        print(f"  kspace shape (Col, Lin, Cha, Par): {slab_kspaces[slab_i].shape}")
        _reconstruct_3d_slab(
            slab_kspaces[slab_i], slab_calibs[slab_i], twix,
            f"{stem}_{label}.nii.gz",
            grappa_factor=grappa_factor, no_grappa=no_grappa, use_cpu=use_cpu,
            gpu_id=gpu_id, slab_label=label,
            affine_override=slab_affines.get(slab_i),
            par_grid=par_grid, par_crop=par_crop,
            intensity=intensity, input_file=input_file, pf_mode=pf_mode,
            # Shading: with stacking the field is fit once on the FUSED volume
            # below (per-slab fields leave slab-boundary steps); per-slab N4
            # only when the slabs are the final outputs (--no-stack).
            bias_correct=bias_correct if no_stack else 'none',
        )

    if n_parallel > 1:
        print(f"Pre-initialising CUDA on {n_parallel} GPU(s)...")
        for gid in gpu_ids[:n_parallel]:
            with torch.cuda.device(gid):
                torch.cuda.init()
                _warmup_torch_linalg(gid)
        print(f"Running {n_slabs} slabs in parallel across GPU(s) {gpu_ids[:n_parallel]}...")
        with ThreadPoolExecutor(max_workers=n_parallel) as executor:
            futures = {
                executor.submit(_process_slab, i, gpu_ids[i % len(gpu_ids)]): i
                for i in range(n_slabs)
            }
            for fut in futures:
                fut.result()
    else:
        gid = gpu_ids[0] if gpu_ids else 0
        for i in range(n_slabs):
            _process_slab(i, gid)

    if no_stack:
        print("\n--no-stack: skipping combined volume; keeping per-slab files only.")
        return

    # Fuse slabs in spatial order.
    print("\nStacking slabs into combined volume...")
    slab_paths = [f"{stem}_slab{i+1:02d}.nii.gz" for i in range(n_slabs)]
    _stack_slab_niis(slab_paths, output_file, n_overlap=tof_overlap)
    if bias_correct == 'n4':
        _n4_correct_fused(output_file)
    if not keep_slabs:
        for path in slab_paths:
            os.remove(path)


def _extract_tof_slabs(raw, dims, ref_raw, ref_dims):
    """Split squeezed TOF raw/refscan arrays into per-slab (Col, Lin, Cha, Par)
    k-space and calibration arrays.

    ``dims``/``ref_dims`` are the squeezed mapVBVD dim labels.  ``Sli`` may be
    absent from either (single-slab TOF squeezes it away; the refscan is
    often shared across slabs) - then there is one slab / one shared calib.
    Calibration arrays missing a target dim get it as a singleton axis.
    Returns ``(slab_kspaces, slab_calibs)`` lists of independent complex64
    copies.
    """
    target_order = ['Col', 'Lin', 'Cha', 'Par']
    has_sli  = 'Sli' in dims
    sli_idx  = dims.index('Sli') if has_sli else None
    n_slabs  = raw.shape[sli_idx] if has_sli else 1
    slab_dims = [d for d in dims if d != 'Sli']

    slab_kspaces = []
    slab_calibs  = []
    for slab_i in range(n_slabs):
        slab_raw = np.take(raw, slab_i, axis=sli_idx) if has_sli else raw
        perm = [slab_dims.index(d) for d in target_order]
        slab_kspaces.append(np.array(slab_raw.transpose(*perm), dtype=np.complex64))

        if ref_raw is None:
            slab_calibs.append(None)
            continue
        if 'Sli' in ref_dims:
            ref_sli_idx = ref_dims.index('Sli')
            n_ref_sli   = ref_raw.shape[ref_sli_idx]
            cal_slab_i  = min(slab_i, n_ref_sli - 1)
            cal_raw  = np.take(ref_raw, cal_slab_i, axis=ref_sli_idx)
            cal_dims = [d for d in ref_dims if d != 'Sli']
        else:
            cal_raw  = ref_raw
            cal_dims = ref_dims

        cal_perm = [cal_dims.index(d) for d in target_order if d in cal_dims]
        if len(cal_perm) == len(target_order):
            calib = np.array(cal_raw.transpose(*cal_perm), dtype=np.complex64)
        else:
            avail   = [d for d in target_order if d in cal_dims]
            p       = [cal_dims.index(d) for d in avail]
            calib_t = np.array(cal_raw.transpose(*p), dtype=np.complex64)
            for ax, d in enumerate(target_order):
                if d not in avail:
                    calib_t = np.expand_dims(calib_t, axis=ax)
            calib = calib_t
        slab_calibs.append(calib)
    return slab_kspaces, slab_calibs


def _n4_correct_fused(main_path):
    """Fit one receive-shading field across the entire slab stack."""
    main = nib.load(main_path)
    data = main.get_fdata(dtype=np.float32)
    field = n4_bias_field(data, mask='percentile')
    out = data / field
    if np.issubdtype(main.get_data_dtype(), np.integer):
        out = np.clip(np.round(out), 0, 32767).astype(np.int16)
    else:
        out = out.astype(np.float32)
    nib.save(nib.Nifti1Image(out, main.affine, main.header), main_path)


def _stack_slab_niis(slab_paths, output_path, n_overlap=0):
    """
    Fuse per-slab NIfTIs along z (axis=2) the way the scanner does.

    Slabs are sorted inferior→superior by each file's own affine z-origin
    (never by file order — the raw-data Sli order does not have to match the
    anatomical order).  Adjacent slabs share an ``n_overlap``-slice band;
    within it the two slabs are combined with a LINEAR cross-fade.  Linear
    feathering was verified empirically against the product DICOM of a 2-slab
    TOF: the per-slice optimal blend weight ramps linearly through the
    overlap with w=0.5 at its centre.

    Slab-profile (TONE ramp) correction: raw MOTSA slabs carry a within-slab
    multiplicative intensity ramp from the ramped excitation that the scanner
    corrects before writing DICOMs.  Left in, it also poisons any
    overlap-median gain matching: the lower slab's top edge and the upper
    slab's bottom edge image the same tissue at the two ENDS of the ramp, so
    their ratio estimates the ramp's end-to-end factor. The edge ratio
    is used to ESTIMATE the common ramp (median over boundaries, robust to
    the anatomy-driven edge slabs), each slab is divided by an exponential
    ramp anchored at 1 mid-slab, and NO inter-slab gain matching is applied —
    the native slab gains already follow the scanner's (coil) trend.

    The combined volume keeps the bottom (most inferior) slab's affine, so
    the fused volume sits at the scanner's patient position.
    """
    niis = [nib.load(p) for p in slab_paths]
    n = len(niis)
    order = np.argsort([nii.affine[2, 3] for nii in niis])
    niis = [niis[i] for i in order]      # niis[0] = bottom slab, niis[-1] = top
    arrays = [nii.get_fdata(dtype=np.float32) for nii in niis]

    # Keep the slabs' stored scale/dtype (e.g. --intensity siemens int16).
    int_in = all(np.issubdtype(nii.get_data_dtype(), np.integer) for nii in niis)

    def _save(combined):
        if int_in:
            combined = np.clip(np.round(combined), 0, 32767).astype(np.int16)
        nib.save(nib.Nifti1Image(combined, niis[0].affine), output_path)
        print(f"  Saving stacked NIfTI → {output_path}  ({combined.shape[2]} slices)")

    if n_overlap <= 0 or n < 2:
        _save(np.concatenate(arrays, axis=2))
        return

    # --- Slab-profile (TONE ramp) correction ---
    # Overlap edge ratio med(lower top band)/med(upper bottom band) = the
    # within-slab ramp's end-to-end factor (same tissue, two ramp ends).
    ratios = []
    for i in range(1, n):
        lo_band = arrays[i - 1][:, :, -n_overlap:]
        hi_band = arrays[i][:, :, :n_overlap]
        med_lo = float(np.median(lo_band[lo_band > 0])) if lo_band.any() else 0.0
        med_hi = float(np.median(hi_band[hi_band > 0])) if hi_band.any() else 0.0
        if med_lo > 0 and med_hi > 0:
            ratios.append(med_lo / med_hi)
    r = float(np.median(ratios)) if ratios else 1.0
    if 0.4 < r < 2.5 and abs(np.log(r)) > 0.02:
        print(f"  Slab profile: dividing out common z-ramp "
              f"(end-to-end factor {r:.3f} from {len(ratios)} overlap(s))")
        for i in range(n):
            nz = arrays[i].shape[2]
            z = (np.arange(nz, dtype=np.float32) - (nz - 1) / 2) / (nz - 1)
            arrays[i] = arrays[i] / (r ** z).reshape(1, 1, -1)

    # --- Linear cross-fade across the overlap band ---
    w_hi = ((np.arange(n_overlap, dtype=np.float32) + 0.5) / n_overlap).reshape(1, 1, -1)
    w_lo = 1.0 - w_hi

    parts = []
    for i in range(n):
        data = arrays[i]
        nz   = data.shape[2]
        z0   = n_overlap if i > 0 else 0
        if i < n - 1:
            blend = data[:, :, nz - n_overlap:] * w_lo + arrays[i + 1][:, :, :n_overlap] * w_hi
            parts.append(data[:, :, z0:nz - n_overlap])
            parts.append(blend)
        else:
            parts.append(data[:, :, z0:])

    _save(np.concatenate(parts, axis=2))


def _reconstruct_3d_slab(kspace, calib, twix, output_file,
                          grappa_factor, no_grappa, use_cpu,
                          gpu_id=0, slab_label='slab', pf_mode='pocs',
                          affine_override=None, flip_image_axes=(),
                          par_grid=None, par_crop=None,
                          intensity='norm255', input_file=None,
                          bias_correct='none'):
    """
    Run the full 3D reconstruction pipeline on a single pre-extracted slab.

    kspace: (Col, Lin, Cha, Par) complex64
    calib:  (Col, Lin, Cha, Par) or (Col, Lin, Cha, 1) complex64
    affine_override: 4x4 NIfTI affine to use instead of deriving one from the
        TWIX header (for headerless inputs, e.g. CC359 .h5).
    flip_image_axes: axes of the reconstructed magnitude volume (Col, Lin, Par)
        to reverse before saving, e.g. (1,) to make a headerless volume's
        anterior-posterior axis genuinely RAS-correct.
    par_grid: full k-space partition count (lPartitions, incl. slice
        oversampling) to zero-fill Par to before the FFT.  Defaults to the
        header image partition count (NImagePar) when not given.
    par_crop: (lo, hi) image-domain slice range to keep after the partition
        FFT — removes the slice-oversampling margin (par_grid → NImagePar).
    """
    n_col, n_lin, n_cha, n_par = kspace.shape
    hdr = twix.hdr
    try:
        t_cols = int(hdr['Config']['NImageCols'])
        t_lins = int(hdr['Config']['NImageLins'])
        t_pars = int(hdr['Config']['NImagePar'])
    except KeyError:
        t_cols, t_lins, t_pars = n_col, n_lin, n_par

    def _cpad(curr, target, attr):
        ctr = int(getattr(twix.image, attr, target // 2)[0]) if hasattr(twix.image, attr) else target // 2
        pre = max(0, target // 2 - ctr)
        return pre, max(0, target - curr - pre)

    par_target = par_grid if par_grid is not None else t_pars
    pad_spec = (
        _cpad(n_col, t_cols, 'centerCol'),
        _cpad(n_lin, t_lins, 'centerLin'),
        (0, 0),
        _cpad(n_par, par_target, 'centerPar'),
    )
    t_shape = (t_cols, t_lins, t_pars)
    affine  = affine_override if affine_override is not None \
        else get_affine_from_twix(twix, t_shape)
    ima_scale = None
    os_factor = 1
    if intensity == 'siemens':
        sf = load_image_scale_factors(input_file) if input_file else {}
        ima_scale = sf.get('ima_scale')
        if ima_scale is None:
            print("  Intensity 'siemens' requested but ImaScaleFactor not found "
                  f"in header; using auto int16 scaling [{slab_label}].")
            ima_scale = 1.0
        else:
            try:
                os_factor = max(1, int(round(float(twix.image.NCol) / n_col)))
            except Exception:
                os_factor = 1
            print(f"  Intensity: siemens (ImaScaleFactor={ima_scale:.6g} x N_fft "
                  f"[Col x{os_factor} OS x Lin x Par]) [{slab_label}]")
    _int_fix = {}   # per-scan auto-rescale factor (see _autoint_fix)

    def _save_scaled(data, aff_out, out_path):
        if intensity == 'norm255':
            out = nib.Nifti1Image(_norm_nifti(data), aff_out)
        elif intensity == 'siemens':
            # ICE FFT normalisation: product of the padded k-space FFT dims
            # (Par on the full lPartitions grid) with the readout restored to
            # its oversampled length.
            n_fft = t_cols * t_lins * par_target * os_factor
            scaled = _autoint_fix(data * ima_scale * n_fft, _int_fix,
                                  label=slab_label)
            out = nib.Nifti1Image(
                np.clip(np.round(scaled), 0, 32767)
                .astype(np.int16), aff_out)
        else:
            out = nib.Nifti1Image(data.astype(np.float32), aff_out)
        nib.save(out, out_path)
        print(f"  Saving NIfTI → {out_path}")

    # --- GRAPPA ---
    if no_grappa:
        print(f"  Skipping GRAPPA ({slab_label}).")
        recon = kspace.copy()
    else:
        recon = None
        if calib.ndim == 4 and calib.shape[3] == kspace.shape[3] \
                and kspace.shape[3] > 1:
            # Full-partition ACS: fit one 3-D (ky, kz, kx) kernel on the whole
            # block, as ICE does.  Per-partition 2-D kernels (36 ACS lines per
            # fit) leave partition-dependent residual aliasing — ghost arcs of
            # the bright anatomy at ±FOV/R.
            print(f"  Running 3D GRAPPA (R={grappa_factor}) "
                  f"[{slab_label}] [GPU {gpu_id}]...")
            try:
                recon = _run_with_gpu_retry(
                    lambda: grappa_recon_volume_3d(kspace, calib, grappa_factor,
                                                   use_cpu, device_id=gpu_id),
                    f"3D GRAPPA [{slab_label}]")
            except Exception as e:
                print(f"  3D GRAPPA failed ({e}); falling back to "
                      f"per-partition 2D GRAPPA.")
        if recon is None:
            print(f"  Running GRAPPA (R={grappa_factor}) on {n_par} partitions [{slab_label}] [GPU {gpu_id}]...")
            recon = _run_grappa(kspace, calib, grappa_factor, use_cpu,
                                grappa_recon_slice, slab_label, device_id=gpu_id)
        # Integrated refscan: keep the measured ACS lines in the final k-space
        # (verified splice; no-op for a non-integrated refscan).
        recon, acs_sup = _splice_measured_acs(recon, calib, kspace, twix,
                                              slab_label)
        # Elliptical scanning: discard lines GRAPPA extrapolated outside the
        # acquired (Lin, Par) support (Siemens keeps them zero).
        sup = _acquired_support_mask(kspace)
        if acs_sup is not None:
            sup |= acs_sup
        n_out = int((~sup).sum())
        if n_out:
            li, pi = np.nonzero(~sup)
            e_out = float((np.abs(recon[:, li, :, pi]) ** 2).sum()
                          / max((np.abs(recon) ** 2).sum(), 1e-30))
            recon[:, li, :, pi] = 0
            print(f"  Elliptical support: zeroed {n_out} (Lin,Par) positions "
                  f"outside acquired extent ({100*e_out:.3f}% of k-space energy) "
                  f"[{slab_label}]")

    # --- Zero-pad ---
    print(f"  Zero-padding to ({t_cols}, {t_lins}, {n_cha}, {par_target})...")
    recon = np.pad(recon, pad_spec)

    # --- Save magnitude NIfTI ---
    def _crop_par(mag):
        """Align the FFT grid to the scanner and remove partition oversampling."""
        mag = np.roll(mag, -1, axis=(0, 1, 2))
        return mag[:, :, par_crop[0]:par_crop[1]] if par_crop is not None else mag

    if pf_mode == 'pocs':
        recon = pocs_partial_fourier(recon, use_cpu=use_cpu, device_id=gpu_id, label=slab_label)
    mag = _crop_par(kspace_to_image_3d(recon))
    if bias_correct == 'n4':
        mag = (mag / n4_bias_field(mag, mask='percentile')).astype(np.float32)
    for ax in flip_image_axes:
        mag = np.flip(mag, axis=ax)
    nii = nib.as_closest_canonical(nib.Nifti1Image(mag, affine))
    _save_scaled(nii.get_fdata(), nii.affine, output_file)


class _AttrDict(dict):
    """dict with attribute access — twix.hdr / hdr.Config facade for the h5 path."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


class _H5HeaderStub:
    """Minimal twix stand-in for ``_reconstruct_3d_slab``.

    Supplies the header target matrix (= acquired matrix, so zero-padding and
    the partial-Fourier check are no-ops).  Has no ``slicePos``/center attrs,
    so centering pads default to zero; the affine comes from the caller via
    ``affine_override`` rather than from this stub.
    """

    def __init__(self, n_col, n_lin, n_par):
        cfg = _AttrDict(NImageCols=n_col, NImageLins=n_lin, NImagePar=n_par)
        self.hdr = _AttrDict(Config=cfg)
        self.image = _AttrDict()


def _reconstruct_h5(input_file, output_file, use_cpu, gpu_ids):
    """Reconstruct fully sampled Calgary-Campinas 3D multi-coil data."""
    kspace = load_cc_h5(input_file)
    n_col, n_lin, n_cha, n_par = kspace.shape
    print(f"k-space (Col, Lin, Cha, Par): {kspace.shape}")

    # Reconstructed magnitude volume shape (Col, Lin, Par) → canonical affine.
    # Saved with the Lin (A, axis 1) and Par (S, axis 2) axes reversed
    # (flip_image_axes=(1, 2)): axis 1 makes the axial view right-side-up, axis 2
    # flips the coronal/sagittal views up/down to the requested orientation.
    affine = cc_canonical_affine((n_col, n_lin, n_par), spacing=(1.0, 1.0, 1.0))
    print("No geometry in HDF5 — using canonical 1 mm-iso sagittal affine "
          "(A/P + S/I flipped; no absolute patient position).")
    stub = _H5HeaderStub(n_col, n_lin, n_par)
    _reconstruct_3d_slab(kspace, None, stub, output_file, grappa_factor=1,
                         no_grappa=True, use_cpu=use_cpu,
                         gpu_id=gpu_ids[0] if gpu_ids else 0,
                         slab_label='volume', affine_override=affine,
                         flip_image_axes=(1, 2))


_FASTMRI_INPLANE_ROT90 = 1       # k for np.rot90 on the (Col, Lin) axes (CCW)
_FASTMRI_FLIP_SLICE = True       # flip the slice axis (superior/inferior order)


def _reconstruct_fastmri(input_file, output_file, grappa_factor, no_grappa,
                         use_cpu, gpu_ids):
    """Read a fastMRI or MosaicMRI acquisition, separating interleaved sets."""
    kspace, geom = load_fastmri_h5(input_file)          # (Col, Cha, Lin, Sli)
    meta = read_fastmri_meta(input_file)
    if meta["is_mosaic"]:
        print("MosaicMRI multi-coil acquisition")
    n_sets = int(meta.get('n_sets') or 1)
    if n_sets < 1 or kspace.shape[-1] % n_sets:
        raise ValueError("Slice count is incompatible with source_set_count.")
    if n_sets > 1:
        # MosaicMRI packs the acquisition sets (the two Dixon echoes) into
        # the slice axis, interleaved per position.  Reconstruct each set as
        # its own volume (_set1, _set2, ...) so no volume alternates contrast
        # from slice to slice; the file's own reconstruction_rss keeps the
        # interleave, so the per-slice benchmark is unaffected.
        n_pos = kspace.shape[-1] // n_sets
        print(f"{n_sets} acquisition sets interleaved along the slice axis "
              f"({kspace.shape[-1]} slices = {n_pos} positions x {n_sets} sets; "
              f"MosaicMRI source_set_count). Writing one volume per set.")
        stem = output_file.removesuffix('.gz').removesuffix('.nii')
        ext = '.nii.gz' if output_file.endswith('.nii.gz') else '.nii'
        for k in range(n_sets):
            sub = np.ascontiguousarray(kspace[..., k::n_sets])
            mean_k = float(np.abs(sub).mean())
            print(f"--- set {k + 1}/{n_sets}: {n_pos} slices, mean |k| "
                  f"{mean_k:.3e} -> {stem}_set{k + 1}{ext}")
            _reconstruct_fastmri_volume(
                sub, geom, meta, f"{stem}_set{k + 1}{ext}", grappa_factor,
                no_grappa, use_cpu, gpu_ids)
        return
    _reconstruct_fastmri_volume(kspace, geom, meta, output_file, grappa_factor,
                                no_grappa, use_cpu, gpu_ids)


def _reconstruct_fastmri_volume(kspace, geom, meta, output_file, grappa_factor,
                                no_grappa, use_cpu, gpu_ids):
    """Reconstruct one (Col, Cha, Lin, Sli) fastMRI/MosaicMRI volume (see
    :func:`_reconstruct_fastmri`, which handles loading and set splitting)."""
    n_col, n_cha, n_lin, n_sli = kspace.shape
    rc = geom['recon_col'] or n_col
    rl = geom['recon_lin'] or n_lin
    # MosaicMRI: the official crop size is the recon_size attribute (== the
    # ISMRMRD reconSpace matrix on the released files; the attribute wins).
    if meta.get('recon_size') and len(meta['recon_size']) >= 2:
        rc, rl = int(meta['recon_size'][0]), int(meta['recon_size'][1])
    dx, dy, dz = geom['spacing']
    orientation = str(meta.get('orientation') or 'AXIAL').upper()
    print(f"k-space (Col, Cha, Lin, Sli): {kspace.shape}")
    print(f"Recon matrix {rc}x{rl}, voxel {dx:.3f}x{dy:.3f}x{dz:.3f} mm, "
          f"{n_sli} slices.")
    print(f"No absolute slice positions in the header — using canonical "
          f"{orientation.lower()} RAS affine (header voxel spacing).")

    gpu_id = gpu_ids[0] if gpu_ids else 0
    # A 90 deg in-plane rotation swaps the readout/phase axes, so build the
    # affine from the post-rotation shape/spacing (odd k swaps Col<->Lin).
    if _FASTMRI_INPLANE_ROT90 % 2:
        affine = fastmri_canonical_affine((rl, rc, n_sli), (dy, dx, dz), orientation)
    else:
        affine = fastmri_canonical_affine((rc, rl, n_sli), (dx, dy, dz), orientation)
    samp = detect_pe_undersampling(kspace)
    if samp['n_missing']:
        r_acq = int(grappa_factor) if grappa_factor and grappa_factor > 1 \
            else samp['factor']
        acs = samp['acs']
        print(f"Acquired k-space is undersampled: {samp['n_missing']}/{n_lin} "
              f"phase-encode lines are zero (estimated R={samp['factor']}"
              + (f", ACS lines {acs[0]}-{acs[1] - 1} ({acs[1] - acs[0]})"
                 if acs else ", no contiguous fully sampled centre") + ").")
        if no_grappa:
            print("  --no-grappa: reconstructing the zero-filled k-space as is "
                  "(aliased).")
        elif acs is None or r_acq < 2:
            print("  Cannot GRAPPA (no ACS block / R<2): reconstructing the "
                  "zero-filled k-space as is (aliased). Use --grappa R to force.")
        else:
            print(f"  GRAPPA R={r_acq} per slice from the embedded ACS block"
                  + (" (--grappa)" if grappa_factor and grappa_factor > 1 else "")
                  + " ...")
            filled = np.zeros_like(kspace, dtype=np.complex64)
            for sli in pbar(range(n_sli), desc='acquired GRAPPA', unit='slice'):
                sig = kspace[..., sli]
                cal = sig[:, :, acs[0]:acs[1]]
                try:
                    filled[..., sli] = grappa_recon_slice_tse(
                        sig, cal, r_acq, use_cpu, gpu_id)
                except Exception as e:
                    print(f"    slice {sli} failed ({e}); keeping zero-filled.")
                    filled[..., sli] = sig
            kspace = filled
    elif grappa_factor and grappa_factor > 1:
        print("Fully sampled k-space. Ignoring --grappa.")

    def _crop_inplane(img):
        """(Col, Lin, Sli) → centre-crop readout/phase to (rc, rl, Sli)."""
        c0 = max(0, (img.shape[0] - rc) // 2)
        l0 = max(0, (img.shape[1] - rl) // 2)
        return img[c0:c0 + rc, l0:l0 + rl]

    def _save(ksp, out_path):
        img_rss, _ = reconstruct_2d_rss(ksp, auto_scale=True)   # (Col, Lin, Sli)
        img = _crop_inplane(img_rss)
        if _FASTMRI_INPLANE_ROT90:
            img = np.rot90(img, k=_FASTMRI_INPLANE_ROT90, axes=(0, 1))
        if _FASTMRI_FLIP_SLICE:
            img = np.flip(img, axis=2)
        img = np.ascontiguousarray(img)
        nib.save(nib.Nifti1Image(_norm_nifti(img), affine), out_path)
        print(f"  Saving NIfTI → {out_path}")
    _save(kspace, output_file)


def _reconstruct_fastmri_prostate_dwi(input_file, output_file):
    """Reconstruct a fastMRI-prostate diffusion .h5 (R=2 EPI, 50 averages).

    Runs the official NYU pipeline (see :mod:`mri_recon.prostate_dwi`):
    trapezoidal EPI regridding, per-slice GRAPPA from the file's calibration
    data, coil combination with the file's sensitivity maps, b50/b1000
    direction averaging, and trace/ADC/b1500 maps.

    Saves the b1000 trace at the -o path, plus ``_TRACE_B50``, ``_ADC`` and
    ``_B1500`` siblings.  The ADC map is saved unscaled (units 1e-6 mm^2/s);
    the others are intensity-normalised like the rest of the tool's outputs.
    No absolute slice positions are in the header, so a canonical axial RAS
    affine (header voxel spacing) is used.  Runs on CPU (NumPy).
    """
    from .prostate_dwi import dwi_reconstruction

    kspace, calibration, sens, epi_params, geom = \
        load_fastmri_prostate_dwi_h5(input_file)
    n_avg, n_sli, n_cha, n_ro, n_pe = kspace.shape
    rc = geom['recon_col'] or n_pe
    rl = geom['recon_lin'] or n_pe
    dx, dy, dz = geom['spacing']
    print(f"k-space (Avg, Sli, Cha, Col, Lin): {kspace.shape}, "
          f"ACS {calibration.shape[-1]} lines/slice")
    print(f"Recon matrix {rc}x{rl}, voxel {dx:.3f}x{dy:.3f}x{dz:.3f} mm, "
          f"{n_sli} slices.")

    img_dict = dwi_reconstruction(kspace, calibration, sens, epi_params,
                                  crop_size=(rc, rl))

    affine = fastmri_axial_affine((rc, rl, n_sli), (dx, dy, dz))
    stem = output_file.removesuffix('.gz').removesuffix('.nii')

    def _save(key, out_path, norm=True):
        img = img_dict[key].transpose(2, 1, 0)      # (Sli, y, x) → (x, y, Sli)
        data = _norm_nifti(img) if norm else img.astype(np.float32)
        nib.save(nib.Nifti1Image(data, affine), out_path)
        print(f"  Saving {key} → {out_path}")

    _save('trace_b1000', output_file)
    _save('trace_b50', f"{stem}_TRACE_B50.nii.gz")
    _save('b1500', f"{stem}_B1500.nii.gz")
    _save('adc_map', f"{stem}_ADC.nii.gz", norm=False)


def _reconstruct_fastmri_prostate_t2(input_file, output_file):
    """Reconstruct fastMRI-prostate T2 with per-average GRAPPA and RSS."""
    from .prostate_t2 import t2_reconstruction

    kspace, calibration, padding, geom = load_fastmri_prostate_t2_h5(input_file)
    n_avg, n_sli, n_cha, n_ro, n_pe = kspace.shape
    rc = geom['recon_col'] or 320
    rl = geom['recon_lin'] or 320
    dx, dy, dz = geom['spacing']
    crop = (rc, rl)
    print(f"k-space (Avg, Sli, Cha, Col, Lin): {kspace.shape}, "
          f"ACS {calibration.shape[-1]} lines/slice, PE pad {padding:g}")
    print(f"Recon matrix {rc}x{rl}, voxel {dx:.3f}x{dy:.3f}x{dz:.3f} mm, "
          f"{n_sli} slices.")

    affine = fastmri_axial_affine((rc, rl, n_sli), (dx, dy, dz))
    img = t2_reconstruction(kspace, calibration, padding, crop)
    nib.save(nib.Nifti1Image(_norm_nifti(img.transpose(2, 1, 0)), affine), output_file)
    print(f"Saving NIfTI → {output_file}")


def _reconstruct_3d(twix, output_file, grappa_factor, no_grappa, use_cpu,
                    echo_combine='separate', gpu_ids=None, cs_opts=None,
                    cha_vec=None, pf_mode='pocs',
                    intensity='norm255', input_file=None, raw_filter_slope=0,
                    bias_correct='none', uni_denoise=True, uni_reg='auto',
                    mp2rage_all=False, cs_acq=None, grappa_par=1, caipi_delta=0,
                    adc_edge_trim=0):
    """Streaming 3D reconstruction: reconstruct → save → free each volume.

    ``grappa_par`` > 1 is 2D PAT (acceleration along Par too, e.g. a 5x5
    GRE); the volume is then always reconstructed with the whole-volume 3D
    GRAPPA kernel (per-partition 2D GRAPPA has empty partitions).

    ``cs_acq``: Siemens CS acquisition parameters (see
    ``utils.detect_cs_protocol``). The acquired k-space is then reconstructed
    with iterative L1-wavelet CS on its own (Lin, Par) sampling pattern
    instead of GRAPPA; the main output is that CS image.
    """
    # Detect the volume dimension before loading.
    img_dims = list(twix.image.sqzDims)
    split_dim = next((d for d in ('Eco', 'Set') if d in img_dims), None)

    # Load k-space; make independent per-volume copies so the raw buffer can be freed.
    print("Loading image k-space...")
    kspace_raw = _load_kspace(twix.image, ['Col', 'Lin', 'Cha', 'Par'], cha_vec=cha_vec,
                              adc_edge_trim=adc_edge_trim)
    if isinstance(kspace_raw, list):
        kspace_list = [np.array(k, dtype=np.complex64) for k in kspace_raw]
    else:
        kspace_list = [np.array(kspace_raw, dtype=np.complex64)]
    del kspace_raw
    multi_vol = len(kspace_list) > 1
    n_vols = len(kspace_list)

    # Human-readable labels.
    if split_dim == 'Set':
        _inv = ['INV1', 'INV2', 'INV3', 'INV4']
        vol_labels = [_inv[i] if i < len(_inv) else f'SET{i+1}' for i in range(n_vols)]
        print(f"MP2RAGE data detected: {n_vols} inversions ({', '.join(vol_labels)})")
    elif split_dim == 'Eco':
        vol_labels = [f'echo{i+1:02d}' for i in range(n_vols)]
        print(f"Multi-echo data detected: {n_vols} echoes")
    else:
        vol_labels = ['volume']

    # Load calibration.
    calib = None
    if 'refscan' not in twix:
        needs_calib = not no_grappa or bias_correct == 'acs'
        if needs_calib:
            raise RuntimeError("No refscan found — cannot run GRAPPA.")
        # Fully sampled scan (PAT off) with --no-grappa: nothing to calibrate.
        print("No refscan in file (PAT off); GRAPPA disabled, no calibration needed.")
    else:
        print("Loading calibration (refscan)...")
        calib_raw = _load_kspace(twix.refscan, ['Col', 'Lin', 'Cha', 'Par'], cha_vec=cha_vec,
                                 adc_edge_trim=adc_edge_trim)
        calib = np.array(calib_raw[0] if isinstance(calib_raw, list) else calib_raw, dtype=np.complex64)
        del calib_raw

    # Log ACS position for diagnostic purposes.
    try:
        if calib is None:
            raise ValueError
        ref_skip = int(twix.refscan.skipLin)
        img_skip = int(twix.image.skipLin)
        acs_len  = calib.shape[1]
        print(f"  Refscan ACS: {acs_len} lines at absolute Lin "
              f"[{ref_skip}:{ref_skip+acs_len}] "
              f"(image skipLin={img_skip}, n_lin={calib.shape[1]})")
    except Exception:
        pass

    # Matrix dimensions from first volume.
    n_col, n_lin, n_cha, n_par = kspace_list[0].shape
    hdr = twix.hdr
    try:
        t_cols = int(hdr['Config']['NImageCols'])
        t_lins = int(hdr['Config']['NImageLins'])
        t_pars = int(hdr['Config']['NImagePar'])
    except KeyError:
        t_cols, t_lins, t_pars = n_col, n_lin, n_par

    def _cpad(curr, target, attr):
        ctr = int(getattr(twix.image, attr, target // 2)[0]) if hasattr(twix.image, attr) else target // 2
        pre = max(0, target // 2 - ctr)
        return pre, max(0, target - curr - pre)

    pad_spec = (
        _cpad(n_col, t_cols, 'centerCol'),
        _cpad(n_lin, t_lins, 'centerLin'),
        (0, 0),
        _cpad(n_par, t_pars, 'centerPar'),
    )
    t_shape = (t_cols, t_lins, t_pars)

    # Slab oversampling crop.
    par_crop = None
    if n_par > t_pars:
        try:
            ctr_par = int(twix.image.centerPar[0])
        except Exception:
            ctr_par = n_par // 2
        half = t_pars // 2
        par_start = max(0, ctr_par - half)
        if par_start + t_pars > n_par:
            par_start = n_par - t_pars
        par_crop = slice(par_start, par_start + t_pars)
        print(f"Slab oversampling: will crop {n_par} → {t_pars} partitions "
              f"[{par_start}:{par_start + t_pars}] in image space.")
    _bias_cache = {}
    if bias_correct == 'acs':
        print("Bias correction: ACS coil-shading map (prescan-normalize style) "
              "will divide the output.")
    elif bias_correct == 'n4':
        print("Bias correction: N4 (SimpleITK) will run on each output volume.")

    # Affine and paths computed once.
    affine = get_affine_from_twix(twix, t_shape)
    stem = output_file.removesuffix('.gz').removesuffix('.nii')
    need_uni = (split_dim == 'Set' and n_vols >= 2)
    uni_only = need_uni and uni_denoise and not mp2rage_all
    if cs_acq and need_uni:
        print("Note: MP2RAGE UNI from a CS acquisition is not implemented yet "
              "(magnitude CS recon per inversion only).")
        need_uni = uni_only = False
    if uni_only:
        print("MP2RAGE outputs: denoised UNI only (_UNI_DEN); "
              "use --mp2rage-all to also write INV1/INV2/UNI.")
    lr_flip = is_space_sequence(twix)
    if lr_flip:
        print("SPACE: mirror-flipping left/right (axial view) on save.")
    ima_scale = None
    os_factor = 1
    if intensity == 'siemens':
        sf = load_image_scale_factors(input_file) if input_file else {}
        ima_scale = sf.get('ima_scale')
        if ima_scale is None:
            print("Intensity 'siemens' requested but ImaScaleFactor not found in "
                  "header; using auto int16 scaling.")
            ima_scale = 1.0
        else:
            # ICE runs an unnormalised inverse FFT on the oversampled readout
            # (numpy's ifft divides by N, and mapvbvd's OS removal halves the
            # k-space amplitude), then multiplies by ImaScaleFactor before the
            # int16 DICOM store.  N is taken from the padded k-space dims at
            # save time, with the readout length restored to its OS size.
            try:
                os_factor = max(1, int(round(float(twix.image.NCol) / n_col)))
            except Exception:
                os_factor = 1
            print(f"Intensity: siemens (ImaScaleFactor={ima_scale:.6g} x N_fft "
                  f"[Col x{os_factor} OS x Lin x Par]; "
                  f"dOverallImageScaleFactor={sf.get('overall')}, "
                  f"dOverallImageScaleCorrectionFactor={sf.get('overall_corr')}). "
                  "Note: scanner prescan-normalize (separate adjustment scan) is "
                  "not replicated.")
    else:
        print(f"Intensity: {intensity}")
    _int_fix = {}   # per-scan auto-rescale factor (see _autoint_fix); shared
    #                 across volumes/inversions so their relative scale holds

    def _canon_save(mag, out_path, fft_shape=None):
        nii = nib.as_closest_canonical(nib.Nifti1Image(mag, affine))
        data = nii.get_fdata()
        aff_out = nii.affine.copy()
        if lr_flip:
            data = data[::-1]
            aff_out[:3, 3] -= aff_out[:3, :3] @ np.array([1.0, -0.5, 0.5])
        if intensity == 'norm255':
            out = nib.Nifti1Image(_norm_nifti(data), aff_out)
        elif intensity == 'siemens':
            n_fft = int(np.prod(fft_shape or mag.shape)) * os_factor
            scaled = _autoint_fix(data * ima_scale * n_fft, _int_fix)
            out = nib.Nifti1Image(
                np.clip(np.round(scaled), 0, 32767)
                .astype(np.int16), aff_out)
        else:
            out = nib.Nifti1Image(data.astype(np.float32), aff_out)
        nib.save(out, out_path)
        print(f"Saving NIfTI → {out_path}")

    def _apply_bias(mag):
        if bias_correct == 'acs':
            if mag.shape not in _bias_cache:
                try:
                    ctr = int(twix.refscan.centerLin[0]) - int(twix.refscan.skipLin)
                except Exception:
                    ctr = calib.shape[1] // 2
                _bias_cache[mag.shape] = acs_bias_map(calib, mag.shape, ctr)
                b = _bias_cache[mag.shape]
                print(f"  ACS bias map {b.shape}: range {b.min():.2f}-{b.max():.2f}")
            return (mag / _bias_cache[mag.shape]).astype(np.float32)
        if bias_correct == 'n4':
            return n4_bias_correct(mag)
        return mag

    def _mag_save(ksp, out_path, device_id):
        if uni_only:   # per-inversion magnitude: intermediate only
            return
        if pf_mode == 'pocs':
            ksp = pocs_partial_fourier(ksp, use_cpu=use_cpu, device_id=device_id)
        mag = _apply_bias(kspace_to_image_3d(ksp))
        fft_shape = mag.shape
        if par_crop is not None:
            mag = mag[:, :, par_crop]
        _canon_save(mag, out_path, fft_shape)

    def _img_save(mag, out_path):
        """Save an already-reconstructed magnitude volume (Col, Lin, Par)."""
        if uni_only:
            return
        mag = _apply_bias(mag)
        fft_shape = mag.shape
        if par_crop is not None:
            mag = mag[:, :, par_crop]
        _canon_save(mag, out_path, fft_shape)


    def _uni_save(ci0, ci1, out_path):
        if not uni_only:
            uni = _compute_uni_from_complex_images(ci0, ci1)
            nii = nib.as_closest_canonical(nib.Nifti1Image(uni, affine))
            nib.save(nii, out_path)
            print(f"  Saved {out_path}")
        if uni_denoise:
            den, factor, _ = robust_uni(ci0, ci1, uni_reg)
            den_path = f"{stem}_UNI_DEN.nii.gz"
            nii = nib.as_closest_canonical(nib.Nifti1Image(den, affine))
            nii.set_data_dtype(np.int16)
            nib.save(nii, den_path)
            print(f"  Saved {den_path} (regularization {factor:g})")

    combined = {}
    combine_echoes = split_dim == 'Eco' and n_vols > 1 and echo_combine != 'separate'
    complex_imgs = {}

    def _process_volume(vol_idx, gpu_id):
        vol_label = vol_labels[vol_idx] if multi_vol else 'volume'
        kspace = kspace_list[vol_idx]
        kspace_list[vol_idx] = None  # free reference for GC

        # GRAPPA (sequential within thread — avoids gGRAPPA re-entrancy issues).
        if no_grappa:
            print(f"CS acquisition: GRAPPA skipped [{vol_label}]." if cs_acq
                  else f"Skipping GRAPPA ({vol_label}).")
            recon = kspace.copy()
        else:
            recon = None
            two_d_pat = grappa_par > 1
            if two_d_pat or (calib.ndim == 4 and calib.shape[3] == kspace.shape[3]
                             and kspace.shape[3] > 1):
                # Full-partition ACS (or 2D PAT, where it is the only option):
                # fit one 3-D (ky, kz, kx) kernel on the whole ACS block, as
                # ICE does.  Per-partition 2-D kernels leave
                # partition-dependent residual aliasing (ghost arcs of the
                # scalp at ±FOV/R).
                r_txt = (f"R={grappa_factor}x{grappa_par}" if two_d_pat
                         else f"R={grappa_factor}")
                print(f"Running 3D GRAPPA ({r_txt}) [{vol_label}] [GPU {gpu_id}]...")
                try:
                    recon = _run_with_gpu_retry(
                        lambda: grappa_recon_volume_3d(kspace, calib,
                                                       grappa_factor, use_cpu,
                                                       device_id=gpu_id,
                                                       grappa_factor_par=grappa_par,
                                                       caipi_delta=caipi_delta),
                        f"3D GRAPPA [{vol_label}]")
                except Exception as e:
                    if two_d_pat:
                        raise RuntimeError(f"3D GRAPPA failed for 2D PAT "
                                           f"(R={grappa_factor}x{grappa_par}): {e}") from e
                    print(f"  3D GRAPPA failed ({e}); falling back to "
                          f"per-partition 2D GRAPPA.")
            if recon is None:
                print(f"Running GRAPPA (R={grappa_factor}) on {n_par} partitions "
                      f"[{vol_label}] [GPU {gpu_id}]...")
                recon = _run_grappa(kspace, calib, grappa_factor, use_cpu,
                                    grappa_recon_slice, vol_label, device_id=gpu_id)
            # With an integrated refscan the ACS block was measured at every
            # line; ICE keeps that measured data in the final k-space, so
            # splice it over the GRAPPA estimates.
            recon, acs_sup = _splice_measured_acs(recon, calib, kspace, twix,
                                                  vol_label)
            # Elliptical scanning: discard lines GRAPPA extrapolated outside
            # the acquired (Lin, Par) support (Siemens keeps them zero).
            sup = _acquired_support_mask(kspace)
            if acs_sup is not None:
                sup |= acs_sup
            n_out = int((~sup).sum())
            if n_out:
                li, pi = np.nonzero(~sup)
                e_out = float((np.abs(recon[:, li, :, pi]) ** 2).sum()
                              / max((np.abs(recon) ** 2).sum(), 1e-30))
                recon[:, li, :, pi] = 0
                print(f"  Elliptical support: zeroed {n_out} (Lin,Par) positions "
                      f"outside acquired extent ({100*e_out:.3f}% of k-space energy) "
                      f"[{vol_label}]")
        del kspace

        # Siemens raw-data apodization on the completed (acquired-extent)
        # k-space: axes Col=0, Lin=1, Par=3 (Cha=2 skipped).
        if raw_filter_slope:
            recon = apply_raw_filter(recon, (0, 1, 3), raw_filter_slope)

        # Zero-pad.
        print(f"Zero-padding to ({t_cols}, {t_lins}, {n_cha}, {t_pars}) [{vol_label}]...")
        recon = np.pad(recon, pad_spec)

        if cs_acq:
            # --- Acquired compressed-sensing scan: iterative CS on the
            # scanner's own variable-density (Lin, Par) pattern.  Coil maps
            # come from the fully sampled centre block (caldir), so the
            # calibration width is fitted to how much of the centre is dense.
            acq_mask = np.abs(recon).sum(axis=(0, 2)) > 0            # (Lin, Par)
            n_acq = int(acq_mask.sum())
            yy, zz = np.meshgrid(
                (np.arange(acq_mask.shape[0]) - acq_mask.shape[0] // 2) / (acq_mask.shape[0] / 2),
                (np.arange(acq_mask.shape[1]) - acq_mask.shape[1] // 2) / (acq_mask.shape[1] / 2),
                indexing='ij')
            n_ell = int(((yy ** 2 + zz ** 2) <= 1.0).sum())
            cw = cs_calib_width(acq_mask, cs_opts['calib_width'])
            print(f"  CS acquisition [{vol_label}]: {n_acq}/{acq_mask.size} (Lin,Par) "
                  f"positions acquired = {100 * n_acq / acq_mask.size:.1f}% of the grid "
                  f"(R={acq_mask.size / n_acq:.2f}; R={n_ell / n_acq:.2f} vs the "
                  f"elliptical region); fully sampled centre -> calib width {cw}")
            out_path = output_file if n_vols == 1 else f"{stem}_{vol_label}.nii.gz"
            print(f"  Iterative CS recon [{vol_label}]...")
            cs_img, _ = cs_l1wavelet_recon_3d(
                recon.transpose(0, 1, 3, 2), acq_mask,
                lamda=cs_opts['lamda'], iters=cs_opts['iters'], calib_width=cw,
                espirit_crop=cs_opts['espirit_crop'],
                coil_combine=cs_opts['coil_combine'],
                device_id=gpu_id, use_cpu=use_cpu)
            _img_save(cs_img, out_path)
            del cs_img
            del recon
            return


        if combine_echoes:
            if pf_mode == 'pocs':
                recon = pocs_partial_fourier(recon, use_cpu=use_cpu, device_id=gpu_id)
            mag = _apply_bias(kspace_to_image_3d(recon))
            combined[vol_idx] = mag if par_crop is None else mag[:, :, par_crop]
        else:
            out_path = output_file if n_vols == 1 else f"{stem}_{vol_label}.nii.gz"
            _mag_save(recon, out_path, gpu_id)
        if need_uni:
            ci = _kspace_to_complex_image(recon)
            if par_crop is not None:
                ci = ci[:, :, par_crop, :]
            complex_imgs[vol_idx] = ci
        del recon
    n_parallel = min(n_vols, len(gpu_ids)) if gpu_ids and len(gpu_ids) > 1 and n_vols > 1 else 1

    if n_parallel > 1:
        print(f"Pre-initialising CUDA on {n_parallel} GPU(s)...")
        for gpu_id in gpu_ids[:n_parallel]:
            with torch.cuda.device(gpu_id):
                torch.cuda.init()
                _warmup_torch_linalg(gpu_id)
        print(f"Running {n_vols} volumes in parallel across GPU(s) "
              f"{gpu_ids[:n_parallel]}...")
        with ThreadPoolExecutor(max_workers=n_parallel) as executor:
            futures = {
                executor.submit(_process_volume, i, gpu_ids[i % len(gpu_ids)]): i
                for i in range(n_vols)
            }
            for fut in futures:
                fut.result()  # re-raise thread exceptions in main thread
    else:
        gpu_id = gpu_ids[0] if gpu_ids else 0
        for i in range(n_vols):
            _process_volume(i, gpu_id)

    del kspace_list


    if combined:
        echoes = np.stack([combined[i] for i in range(n_vols)], axis=-1)
        if echo_combine == 'sos':
            echoes = np.sqrt(np.sum(echoes ** 2, axis=-1))
        _canon_save(echoes, output_file, t_shape)

    if need_uni:
        _uni_save(complex_imgs[0], complex_imgs[1], f"{stem}_UNI.nii.gz")


def _reconstruct_tse(twix, output_file, grappa_factor, no_grappa, use_cpu,
                     skip_reorder, gpu_ids=None, cha_vec=None, adc_edge_trim=0):
    # Load k-space → (Col, Cha, Lin, Sli)
    print("Loading image k-space...")
    twix.image.squeeze = True
    if 'Seg' in twix.image.sqzDims:
        n_seg = int(twix.image.NSeg)
        twix.image.flagIgnoreSeg = True
        print(f"  Seg: streaming {n_seg} segments during read (no OOM).")
    kspace_raw = _read_raw(twix.image, adc_edge_trim)
    dims = list(twix.image.sqzDims)
    kspace_raw = _apply_cha_correction(kspace_raw, dims, cha_vec, twix.image)
    print(f"  dims={dims}  shape={kspace_raw.shape}")

    if 'Seg' in dims:
        kspace = interleave_segments(kspace_raw, dims)
        del kspace_raw
    else:
        kspace = np.ascontiguousarray(kspace_raw.transpose(
            dims.index('Col'), dims.index('Cha'), dims.index('Lin'), dims.index('Sli')))
        del kspace_raw

    n_col, n_cha, n_lin, n_sli = kspace.shape
    print(f"  Col={n_col}  Cha={n_cha}  Lin={n_lin}  Sli={n_sli}")

    if no_grappa:
        print("Skipping GRAPPA.")
        recon = kspace.copy()
    else:
        if 'refscan' not in twix:
            raise RuntimeError("No refscan found — cannot run GRAPPA.")
        print("Loading calibration (refscan)...")
        twix.refscan.squeeze = True
        if 'Seg' in twix.refscan.sqzDims:
            twix.refscan.flagIgnoreSeg = True
        calib_raw = _read_raw(twix.refscan, adc_edge_trim)
        r_dims = list(twix.refscan.sqzDims)
        calib_raw = _apply_cha_correction(calib_raw, r_dims, cha_vec, twix.refscan)
        if 'Seg' in r_dims:
            calib = interleave_segments(calib_raw, r_dims)
            del calib_raw
        else:
            calib = np.ascontiguousarray(calib_raw.transpose(
                r_dims.index('Col'), r_dims.index('Cha'), r_dims.index('Lin'), r_dims.index('Sli')))
            del calib_raw
        recon = _run_grappa(kspace, calib, grappa_factor, use_cpu, grappa_recon_slice_tse,
                            'Slice', device_id=gpu_ids[0] if gpu_ids else 0)

    if not skip_reorder:
        print("Reordering slices (interleaved two-half scheme)...")
        recon = reorder_slices_interleaved(recon)

    dx, dy, dz = get_voxel_spacing_from_twix(twix, n_col, n_lin)
    print(f"Voxel spacing: {dx:.3f} x {dy:.3f} x {dz:.3f} mm")

    voxel_spacing = (dx, dy, dz)
    print("Reconstructing (NIfTI / TSE)...")
    img_rss, _ = reconstruct_2d_rss(recon, auto_scale=True)
    # img_rss: (Col, Lin, Sli) → transpose → (Lin, Col, Sli) for NIfTI
    data = _norm_nifti(np.abs(img_rss).transpose(1, 0, 2))

    affine = get_affine_from_twix_2d(twix, n_col, n_lin, n_sli, voxel_spacing)
    if affine is None:
        dx, dy, dz = voxel_spacing
        affine = np.diag([dy, dx, dz, 1.0])

    print(f"Saving NIfTI → {output_file}")
    nib.save(nib.Nifti1Image(data, affine), output_file)
# ---------------------------------------------------------------------------

def _kspace_to_complex_image(ksp):
    """(Col, Lin, Cha, Par) k-space → (Col, Lin, Par, Cha) complex image."""
    hybrid = ifft_readout(ksp).transpose(0, 1, 3, 2)  # (Col, Lin, Par, Cha)
    return np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(hybrid, axes=(1, 2)), axes=(1, 2)),
        axes=(1, 2),
    )


def _compute_uni_from_complex_images(img1, img2):
    """
    Compute MP2RAGE UNI from (Col, Lin, Par, Cha) complex image arrays.
    Formula: Re(conj(INV1)*INV2) / (|INV1|² + |INV2|²) → scaled to [0, 4095].
    """
    num, denom = uni_terms(img1, img2)
    return to_uni_scale(uni_from_terms(num, denom))
