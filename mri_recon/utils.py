"""Shared GRAPPA, geometry, and image reconstruction utilities."""
import contextlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

from ._ggrappa.grappaND import GRAPPA_Recon
from .progress import pbar_kwargs


def _grappa_progress_kwargs(desc, unit):
    return {'tqdm_kwargs': pbar_kwargs(desc, unit=unit)}


def ifft_readout(data):
    """Centred 1D IFFT along readout (axis 0)."""
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(data, axes=0), axis=0), axes=0)


def kspace_to_image_3d(recon_clchap):
    """
    Reconstruct (Col, Lin, Cha, Par) k-space to a magnitude image.
    Applies readout IFFT, then 2-D phase+partition IFFT, then RSS over channels.
    Returns real-valued array of shape (Col, Lin, Par).
    """
    hybrid = ifft_readout(recon_clchap).transpose(0, 1, 3, 2)  # (Col, Lin, Par, Cha)
    img = np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(hybrid, axes=(1, 2)), axes=(1, 2)),
        axes=(1, 2),
    )
    return np.sqrt(np.sum(np.abs(img) ** 2, axis=-1))


def pocs_partial_fourier(clchap, iters=8, use_cpu=False, device_id=None, label=''):
    """POCS partial-Fourier completion of (Col, Lin, Cha, Par) k-space.

    Fills exactly the unmeasured samples whose conjugate-mirror sample WAS
    measured (the partial-Fourier region along any of readout / phase /
    partition, and the elliptical-shutter corners), using the standard POCS
    iteration: the image phase is constrained to a low-resolution estimate
    from the symmetric k-space centre, the measured samples are re-imposed
    every iteration, and everything outside measured+mirror support stays
    zero — so no super-resolution content is invented beyond the acquired
    band.  This is what the scanner's homodyne step does; plain zero-filling
    instead blurs along the PF axes and shifts the image a sub-voxel in the
    asymmetric direction.

    Per-coil (each coil keeps its own phase); measured data is bit-exact in
    the output.  Returns a new array; the input is not modified.  A grid with
    no conjugate-fillable samples (fully symmetric acquisition) is returned
    unchanged.
    """
    k = np.asarray(clchap)
    measured = np.abs(k).sum(axis=2) > 0                       # (Col, Lin, Par)

    def _mirror(m):
        for ax in range(3):
            m = np.roll(np.flip(m, axis=ax), 1, axis=ax)       # i -> (n - i) mod n
        return m

    mirr = _mirror(measured)
    fill = ~measured & mirr
    if not fill.any():
        return clchap
    sym = measured & mirr
    # separable Hann low-pass over the symmetric band -> phase estimate
    win = np.ones(measured.shape, dtype=np.float32)
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        band = np.flatnonzero(sym.any(axis=other))
        w = np.zeros(measured.shape[ax], dtype=np.float32)
        if band.size >= 4:
            w[band[0]:band[-1] + 1] = np.hanning(band[-1] + 1 - band[0])
        else:
            w[:] = 1.0
        win *= w.reshape([-1 if a == ax else 1 for a in range(3)])
    keep = measured | fill
    print(f"  POCS PF: filling {100 * fill.sum() / fill.size:.1f}% of the grid "
          f"from conjugate symmetry ({iters} iters){f' [{label}]' if label else ''}")

    use_gpu = torch.cuda.is_available() and not use_cpu
    dev = torch.device(f'cuda:{device_id}' if use_gpu and device_id is not None
                       else 'cuda' if use_gpu else 'cpu')

    def _run(xp, to, fro):
        m_t, keep_t, win_t = to(measured), to(keep), to(win)
        out = np.empty_like(k)
        for c in range(k.shape[2]):
            k0 = to(np.ascontiguousarray(k[:, :, c, :]))
            ifft3 = lambda a: xp.fft.fftshift(xp.fft.ifftn(xp.fft.ifftshift(a)))
            fft3 = lambda a: xp.fft.fftshift(xp.fft.fftn(xp.fft.ifftshift(a)))
            phase = xp.exp(1j * xp.angle(ifft3(k0 * win_t)))
            kk = k0
            for _ in range(iters):
                x = xp.abs(ifft3(kk)) * phase
                kk = fft3(x)
                kk = xp.where(m_t, k0, kk)
                kk = xp.where(keep_t, kk, xp.zeros_like(kk))
            out[:, :, c, :] = fro(kk)
        return out

    try:
        if dev.type == 'cuda':
            return _run(torch, lambda a: torch.as_tensor(a, device=dev), lambda a: a.cpu().numpy())
        raise RuntimeError('cpu path')
    except RuntimeError as e:
        if 'cpu path' not in str(e):
            print(f"  POCS PF: GPU failed ({e}); falling back to CPU.")
        return _run(np, lambda a: a, lambda a: a)


def get_voxel_spacing_from_twix(twix, n_cols, n_lins, n_third=None):
    """
    Extract (dx, dy, dz) voxel sizes in mm from a TWIX header.

    dx = RoFOV / n_cols,  dy = PeFOV / n_lins.
    dz fallback chain: MeasYaps sSliceArray dThickness → Config SliceThickness → 1.0 mm.
    For 3-D slab protocols pass n_third = number of partitions so that the total
    slab thickness is divided into per-partition spacing automatically.
    """
    hdr = twix.hdr
    try:
        dx = float(hdr.Config.RoFOV) / n_cols
        dy = float(hdr.Config.PeFOV) / n_lins
    except Exception:
        dx, dy = 1.0, 1.0

    dz = None
    if 'MeasYaps' in hdr:
        try:
            val = hdr['MeasYaps'].get(('sSliceArray', 'asSlice', '0', 'dThickness'))
            if val is not None and float(val) > 0:
                slab = float(val)
                dz = slab / n_third if (n_third and slab > 10 and n_third > 10) else slab
        except Exception:
            pass
    if dz is None:
        for key in ('SliceThickness', 'thickness'):
            try:
                val = hdr['Config'].get(key)
                if val is not None and float(val) > 0:
                    dz = float(val)
                    break
            except Exception:
                pass
    if dz is None:
        dz = 1.0
        print("Warning: Could not determine slice/partition spacing — defaulting to 1.0 mm.")
    return dx, dy, dz


# ---------------------------------------------------------------------------
# Header / geometry helpers
# ---------------------------------------------------------------------------

def detect_protocol_params(twix):
    """
    Read ACS lines and partial-Fourier fraction from the TWIX MeasYaps header.
    Returns dict with keys: acs_lines, slice_pf, yaps_dump.
    """
    params = {'acs_lines': None, 'slice_pf': None, 'yaps_dump': {}}
    pf_map = {1: 0.5, 2: 0.625, 4: 0.75, 8: 0.875, 16: 1.0}

    try:
        hdr = twix.hdr
        if 'MeasYaps' in hdr:
            yaps = hdr['MeasYaps']

            ref_lines_pe = yaps.get(('sPat', 'lRefLinesPE'))
            if ref_lines_pe is not None:
                params['acs_lines'] = int(ref_lines_pe)

            val_pf = yaps.get(('sKSpace', 'ucSlicePartialFourier'))
            if val_pf is not None:
                params['slice_pf'] = pf_map.get(int(val_pf))
                params['yaps_dump']['ucSlicePartialFourier'] = int(val_pf)

    except Exception as e:
        print(f"Warning: Error probing protocol parameters: {e}")

    return params


def detect_cs_protocol(twix):
    """Siemens Compressed-Sensing acquisition parameters, or None.

    Product CS (VE11+/XA, e.g. "MPRAGE CS6") sets ``sPat.ucPATMode = 8192``
    and describes the variable-density pattern with ``dTotalAccelFact``
    (overall R), ``lAccelFactCenter`` / ``lAccelFactPeriph`` (density of the
    inner and outer k-space regions) and a separate low-res refscan of
    ``lRefLinesPE`` x ``lRefLines3D`` lines.  Such data cannot be GRAPPA'd
    (the (Lin, Par) pattern is random) and is reconstructed with iterative
    L1-wavelet CS on its own sampling mask instead.
    """
    try:
        my = twix.hdr.get('MeasYaps', {})
        mode = my.get(('sPat', 'ucPATMode'))
        if mode is None or int(mode) != 8192:
            return None
        g = lambda k, d=None: my.get(('sPat', k), d)
        return dict(accel=float(g('dTotalAccelFact', 0) or 0),
                    center=int(g('lAccelFactCenter', 0) or 0),
                    periph=int(g('lAccelFactPeriph', 0) or 0),
                    ref_lines=(int(g('lRefLinesPE', 0) or 0),
                               int(g('lRefLines3D', 0) or 0)))
    except Exception as e:
        print(f"Warning: Error probing CS protocol: {e}")
        return None


def cs_calib_width(mask, cap=24, min_fill=0.95, floor=8):
    """Largest even (Lin, Par) centre box of an acquired CS mask that is at
    least ``min_fill`` sampled, capped at ``cap`` — the calibration width for
    direct (caldir) coil maps from the data's own dense centre."""
    mask = np.asarray(mask, bool)
    cy, cz = mask.shape[0] // 2, mask.shape[1] // 2
    best = floor
    for w in range(floor, cap + 1, 2):
        box = mask[max(0, cy - w // 2):cy + w // 2, max(0, cz - w // 2):cz + w // 2]
        if box.size and box.mean() >= min_fill:
            best = w
        else:
            break
    return best


def detect_tof_slab_overlap(twix):
    """
    Number of overlapping slices between adjacent slabs, from TWIX geometry.

    Reads slab thickness and center positions from MeasYaps, computes the
    physical overlap between adjacent slabs (= -dDistFact * thickness), then
    converts to image slices (thickness / NImagePar each).  This is the total
    width of the shared band the scanner cross-fades when fusing slabs.
    Returns 0 if parameters cannot be read or there is no overlap.
    """
    try:
        my = twix.hdr.get("MeasYaps", {})
        n_slabs = int(my.get(('sSliceArray', 'lSize'), 0) or 0)
        if n_slabs < 2:
            return 0

        thickness = float(my.get(('sSliceArray', 'asSlice', '0', 'dThickness'), 0) or 0)
        if not thickness:
            return 0

        # Slab normal (unit vector along the partition direction)
        nx = float(my.get(('sSliceArray', 'asSlice', '0', 'sNormal', 'dSag'), 0) or 0)
        ny = float(my.get(('sSliceArray', 'asSlice', '0', 'sNormal', 'dCor'), 0) or 0)
        nz = float(my.get(('sSliceArray', 'asSlice', '0', 'sNormal', 'dTra'), 0) or 0)
        if nx == 0 and ny == 0 and nz == 0:
            nz = 1.0

        # Project each slab centre onto the normal to get 1-D positions
        positions = []
        for i in range(n_slabs):
            s = str(i)
            px = float(my.get(('sSliceArray', 'asSlice', s, 'sPosition', 'dSag'), 0) or 0)
            py = float(my.get(('sSliceArray', 'asSlice', s, 'sPosition', 'dCor'), 0) or 0)
            pz = float(my.get(('sSliceArray', 'asSlice', s, 'sPosition', 'dTra'), 0) or 0)
            positions.append(px * nx + py * ny + pz * nz)

        spacings = [abs(positions[i + 1] - positions[i]) for i in range(n_slabs - 1)]
        spacing = sum(spacings) / len(spacings)
        overlap_mm = thickness - spacing
        if overlap_mm <= 0:
            return 0

        t_pars = int(twix.hdr.Config.NImagePar)
        partition_mm = thickness / t_pars
        return max(0, round(overlap_mm / partition_mm))
    except Exception:
        return 0


def detect_grappa_factor(twix_image):
    """
    Infer GRAPPA acceleration factor from the gap pattern in Lin (phase-encode) indices.
    Returns the median gap if > 1, else 1 for fully sampled, or None on failure.
    """
    try:
        if not hasattr(twix_image, 'Lin'):
            return None
        lin_indices = twix_image.Lin
        if lin_indices is None or len(lin_indices) <= 1:
            return None
        unique_lines = np.unique(lin_indices)
        if len(unique_lines) <= 1:
            return None
        gaps = np.diff(sorted(unique_lines))
        if np.any(gaps > 1):
            return int(np.median(gaps))
        return 1
    except Exception as e:
        print(f"Warning: Error detecting GRAPPA factor: {e}")
        return None


def detect_pat_factors(twix):
    """Parallel-imaging factors of a 3D acquisition: ``{'lin': R_pe, 'par':
    R_3d, 'delta': caipi_shift}``.

    Siemens 3D PAT may accelerate both phase-encode axes (``sPat.lAccelFactPE``
    x ``sPat.lAccelFact3D``, e.g. a 5x5 GRE): only every R_pe-th line AND
    every R_3d-th partition is sampled, so per-partition 2D GRAPPA sees empty
    partitions.  The header values are preferred; when missing they are
    replaced by the index gaps of the acquired (Lin, Par) lattice.  ``delta``
    is the CAIPIRINHA kz shift between consecutive sampled ky rows (0 for a
    regular lattice), measured from the lattice itself.
    """
    res = {'lin': 1, 'par': 1, 'delta': 0}
    img = getattr(twix, 'image', None)
    lin = np.asarray(getattr(img, 'Lin', None) if img is not None else None)
    par = np.asarray(getattr(img, 'Par', None) if img is not None else None)
    have_idx = lin.ndim == 1 and par.ndim == 1 and lin.size > 1 and par.size == lin.size
    try:
        my = twix.hdr.get('MeasYaps', {})
        h_lin = my.get(('sPat', 'lAccelFactPE'))
        h_par = my.get(('sPat', 'lAccelFact3D'))
    except Exception:
        h_lin = h_par = None

    def _gap(idx):
        u = np.unique(idx.astype(int))
        if u.size <= 1:
            return 1
        g = np.diff(u)
        return int(np.median(g)) if np.any(g > 1) else 1

    r_lin = int(h_lin) if h_lin else (_gap(lin) if have_idx else 1)
    if have_idx:
        lin_i, par_i = lin.astype(int), par.astype(int)
        rows = np.unique(lin_i)
        # per-row partition sets: gap within a row = R_3d (also under CAIPI)
        g_par = _gap(par_i[lin_i == rows[len(rows) // 2]]) if rows.size else 1
        r_par = int(h_par) if h_par else g_par
        if r_par > 1 and rows.size > 1:
            o = [int(np.min(par_i[lin_i == r])) % r_par for r in rows[:min(8, rows.size)]]
            res['delta'] = int(np.median(np.diff(o)) % r_par) if len(o) > 1 else 0
    else:
        r_par = int(h_par) if h_par else 1
    res['lin'], res['par'] = max(r_lin, 1), max(r_par, 1)
    return res


def get_affine_from_twix(twix, t_shape):
    """
    Build a RAS NIfTI affine from the TWIX slicePos quaternion and FOV/matrix info.
    t_shape: (n_cols, n_lins, n_pars)

    Siemens convention: quat col0=phase, col1=readout, col2=slice-normal.
    Volume axes are (Col=readout, Lin=phase, Par=slice), so we reorder to [1, 0, 2].
    Per-orientation sign corrections prevent 180-degree flips for sag/cor acquisitions.
    """
    try:
        sp = twix.image.slicePos[0]
        pos, rot_mat = sp[:3], R.from_quat(sp[3:]).as_matrix()
    except Exception as e:
        print(f"Warning: Could not extract affine from slicePos ({e}). Using identity.")
        return np.eye(4)

    n_cols, n_lins, n_pars = t_shape
    dr, dp, ds = get_voxel_spacing_from_twix(twix, n_cols, n_lins, n_third=n_pars)
    print(f"Voxel size: {dr:.3f} x {dp:.3f} x {ds:.3f} mm")

    dominant = int(np.argmax(np.abs(rot_mat[:, 2])))
    orientation = ['sagittal', 'coronal', 'axial'][dominant]
    print(f"Detected acquisition orientation: {orientation}")

    # The sagittal partition sign is required for left-right alignment.
    signs = {'sagittal': [-1., -1., -1.], 'coronal': [-1., 1., 1.], 'axial': [1., 1., 1.]}
    rot_reordered = rot_mat[:, [1, 0, 2]] * np.array(signs[orientation])

    affine_lps = rot_reordered @ np.diag([dr, dp, ds])
    center_idx = np.array([(n_cols - 1) / 2, (n_lins - 1) / 2, (n_pars - 1) / 2])
    full_lps = np.eye(4)
    full_lps[:3, :3] = affine_lps
    full_lps[:3, 3] = pos - affine_lps @ center_idx
    return np.diag([-1, -1, 1, 1]) @ full_lps


def get_tof_slab_affines(twix, t_shape):
    """
    Per-slab RAS affines for a multi-slab 3D (TOF) acquisition.

    Unlike ``get_affine_from_twix`` (which uses the first mdb's slicePos for
    the whole volume), this groups ``twix.image.slicePos`` by the Sli counter
    so every slab gets its own centre — the Sli order in the raw data does NOT
    have to match the header's asSlice order (observed reversed on VE11).

    t_shape: (n_cols, n_lins, n_pars) of one reconstructed slab AFTER
    slice-oversampling removal (n_pars = NImagePar).

    Conventions for axial TOF slabs:
      - the phase column sign is flipped vs get_affine_from_twix ('axial'
        signs [1,-1,1]), which fixes an R-L mirror of the canonical image;
      - in-plane centre voxel is n/2-1 (matches the scanner DICOM grid),
        partition centre is (n-1)/2.

    Returns {sli_index: 4x4 affine} for a (Col, Lin, Par) slab volume.
    """
    img = twix.image
    sli = np.asarray(img.Sli).astype(int).ravel()
    sp = np.asarray(img.slicePos)
    n_cols, n_lins, n_pars = t_shape
    dr, dp, ds = get_voxel_spacing_from_twix(twix, n_cols, n_lins, n_third=n_pars)

    affines = {}
    for s in np.unique(sli):
        row = sp[sli == s][0]
        pos, rot_mat = row[:3], R.from_quat(row[3:]).as_matrix()
        dominant = int(np.argmax(np.abs(rot_mat[:, 2])))
        orientation = ['sagittal', 'coronal', 'axial'][dominant]
        signs = {'sagittal': [-1., -1., 1.], 'coronal': [-1., 1., 1.],
                 'axial': [1., -1., 1.]}
        rot_reordered = rot_mat[:, [1, 0, 2]] * np.array(signs[orientation])
        affine_lps = rot_reordered @ np.diag([dr, dp, ds])
        center_idx = np.array([n_cols / 2 - 1, n_lins / 2 - 1, (n_pars - 1) / 2])
        full_lps = np.eye(4)
        full_lps[:3, :3] = affine_lps
        full_lps[:3, 3] = pos - affine_lps @ center_idx
        affines[int(s)] = np.diag([-1, -1, 1, 1]) @ full_lps
    return affines


def get_slice_orientation(twix):
    """Return 'sagittal', 'coronal', or 'axial' based on the slice normal vector."""
    try:
        sp = twix.image.slicePos[0]
        rot_mat = R.from_quat(sp[3:]).as_matrix()
        normal = rot_mat[:, 2]
        labels = ['sagittal', 'coronal', 'axial']
        return labels[int(np.argmax(np.abs(normal)))]
    except Exception:
        return 'unknown'


# ---------------------------------------------------------------------------
# GRAPPA reconstruction helpers
# ---------------------------------------------------------------------------

def align_grappa_output(out, sig, lin_axis=1, max_shift=4, tol=0.05):
    """Re-register a GRAPPA result to its input k-space grid along the
    phase-encode axis, then re-impose the acquired lines (data consistency).

    gGRAPPA's valid-region cropping can hand the k-space back displaced by a
    line relative to the input grid (the pad/crop bookkeeping assumes a
    symmetric trim that gGRAPPA does not guarantee; observed: -1 along Lin).
    A uniform displacement is invisible in the magnitude image but breaks
    everything keyed to absolute line indices downstream: elliptical-support
    masking, ACS splicing and zero-pad centring.  The acquired (non-zero)
    lines of ``sig`` are used as anchors; once aligned, they are overwritten
    with the measured data so GRAPPA never perturbs acquired samples.
    """
    sum_axes = tuple(a for a in range(sig.ndim) if a != lin_axis)
    acq = np.abs(sig).sum(axis=sum_axes) > 0
    lines = np.flatnonzero(acq)
    if lines.size == 0:
        return out
    n = sig.shape[lin_axis]
    sig_m = np.moveaxis(sig, lin_axis, 0)
    out_m = np.moveaxis(out, lin_axis, 0)
    best_s, best_e = 0, np.inf
    errs = {}
    for s in range(-max_shift, max_shift + 1):
        ok = lines[(lines + s >= 0) & (lines + s < n)]
        if ok.size == 0:
            continue
        num = float(np.abs(out_m[ok + s] - sig_m[ok]) .astype(np.float64).__pow__(2).sum())
        den = float(np.abs(sig_m[ok]).astype(np.float64).__pow__(2).sum())
        e = np.sqrt(num / max(den, 1e-30))
        errs[s] = e
        if e < best_e:
            best_s, best_e = s, e
    if best_e > tol:
        # gGRAPPA sometimes reconvolves the acquired lines too, so even the
        # correctly-registered grid carries a ~10% residual.  The shift is
        # still unambiguous when its error clearly beats every other shift
        # (wrong shifts compare uncorrelated k-space lines, rel err ~1);
        # accept it on that margin — re-imposing the measured lines below
        # restores exact data consistency either way.
        second = min((e for s, e in errs.items() if s != best_s), default=np.inf)
        if best_e < 0.5 * second:
            print(f"  GRAPPA output registered on relative margin "
                  f"(shift {best_s}, rel err {best_e:.3f} vs next-best "
                  f"{second:.3f}); re-imposing acquired lines.")
        else:
            print(f"  Warning: GRAPPA output failed to register to the input grid "
                  f"(best shift {best_s}, rel err {best_e:.3f}); leaving as-is.")
            return out
    if best_s != 0:
        out_m = np.roll(out_m, -best_s, axis=0)
        if best_s > 0:
            out_m[-best_s:] = 0
        else:
            out_m[:-best_s] = 0
    out_m[lines] = sig_m[lines]
    return np.moveaxis(out_m, 0, lin_axis)


def ggrappa_pad_spec(af, kernel_size, acs_shape):
    """Zero-padding (pre, post) per (ky, kz, kx) that makes gGRAPPA's output
    land exactly on the input grid.

    ``apply_grappa_kernel`` trims ``(af - pos) % tbl + pos`` samples at the
    start and ``sbl - pos - tbl`` at the end of every axis, where the source
    block ``sbl`` is the kernel footprint ``(k-1)*af+1`` (capped at the ACS
    extent) and the target block ``tbl`` is ``af``.  Padding by those same
    amounts gives an output of the input shape with no displacement.
    ``acs_shape`` is (acsky, acskz, acskx).
    """
    pads = []
    for i in range(3):
        a = af[i] if i < 2 else 1
        k = kernel_size[i]
        pat = (k - 1) * a + 1 if i < 2 else k
        sbl = min(pat, acs_shape[i])
        tbl = a
        pos = (sbl - 1) // 2 if i == 2 else (sbl - tbl) // 2
        pre = (a - pos) % tbl + pos
        post = sbl - pos - tbl
        pads.append((int(pre), int(post)))
    return pads


def grappa_recon_volume_3d(kspace, calib, grappa_factor, use_cpu=False,
                           device_id=0, acs_kx=48, grappa_factor_par=1,
                           caipi_delta=0, kernel_size=(4, 4, 5)):
    """Whole-volume 3D GRAPPA for a (Col, Lin, Cha, Par) k-space with a 3-D
    ACS block (Col, acsLin, Cha, acsPar).

    One (ky, kz, kx) kernel is fitted on the complete 3-D ACS block and
    applied to the whole volume -- the way ICE reconstructs 3-D PAT scans.
    This is the only option for 2D-accelerated PAT (``grappa_factor`` along
    Lin x ``grappa_factor_par`` along Par, optional CAIPIRINHA ``caipi_delta``):
    with every R_par-th partition sampled, per-partition 2-D kernels have
    nothing to work on.  For 1-D PAT, fitting per-partition 2-D kernels
    instead (36 ACS lines per fit, tiny ACS amplitude at outer partitions)
    leaves partition-dependent residual aliasing that shows up as
    anatomy-locked ghost arcs of the bright scalp at +-FOV/R.  The ACS is
    cropped to ``acs_kx`` central readout columns for the fit (the kernel is
    shift-invariant; full-kx training matrices do not fit in GPU memory).

    The ACS block need not share the volume's partition extent: it is only
    used to fit the kernel.  The signal is zero-padded by exactly what
    gGRAPPA trims (``ggrappa_pad_spec``) so the result is on the input grid;
    the output is still verified against the acquired (Lin, Par) anchors
    (registered if gGRAPPA displaced it) and the acquired lines are then
    re-imposed exactly.  Raises if registration fails; callers fall back to
    the per-partition path for 1-D PAT.
    """
    use_cuda = not use_cpu and torch.cuda.is_available()
    af = [int(grappa_factor), int(grappa_factor_par)]
    sig = torch.from_numpy(np.ascontiguousarray(kspace.transpose(2, 1, 3, 0)))
    acs = torch.from_numpy(np.ascontiguousarray(np.asarray(calib).transpose(2, 1, 3, 0)))
    kx0 = max(0, acs.shape[-1] // 2 - acs_kx // 2)
    acs = acs[..., kx0:kx0 + acs_kx]
    (py0, py1), (pz0, pz1), (px0, px1) = ggrappa_pad_spec(af, kernel_size, acs.shape[1:])
    sig_p = F.pad(sig, (px0, px1, pz0, pz1, py0, py1, 0, 0))
    ctx = torch.cuda.device(device_id) if use_cuda else contextlib.nullcontext()
    with ctx:
        res_t, _ = GRAPPA_Recon(sig_p, acs, af=af, delta=int(caipi_delta),
                                kernel_size=tuple(kernel_size), cuda=use_cuda,
                                quiet=False,
                                **_grappa_progress_kwargs('  3D GRAPPA apply', 'ky-blk'))
    res = res_t.cpu().numpy()
    del res_t
    # gGRAPPA's trim should return the input grid exactly; centre-crop/pad
    # defensively, then register on the acquired anchors.
    tgt = (kspace.shape[2], kspace.shape[1], kspace.shape[3], kspace.shape[0])
    if res.shape != tgt:
        full = np.zeros(tgt, dtype=res.dtype)
        src = tuple(slice(max(0, (h - w) // 2), max(0, (h - w) // 2) + min(h, w))
                    for h, w in zip(res.shape, tgt))
        dst = tuple(slice(max(0, (w - h) // 2), max(0, (w - h) // 2) + min(h, w))
                    for h, w in zip(res.shape, tgt))
        full[dst] = res[src]
        res = full
    out = np.ascontiguousarray(res.transpose(3, 1, 0, 2))   # (Col, Lin, Cha, Par)
    acq = np.abs(kspace).sum(axis=(0, 2)) > 0               # (Lin, Par)
    li, pi = np.nonzero(acq)
    step = max(1, li.size // 512)
    ls, ps = li[::step], pi[::step]
    best = (0, 0, 0, np.inf)
    for s_lin in range(-2, 3):
        for s_par in range(-2, 3):
            ok = (ls + s_lin >= 0) & (ls + s_lin < out.shape[1]) \
                & (ps + s_par >= 0) & (ps + s_par < out.shape[3])
            a_full = out[:, ls[ok] + s_lin, :, ps[ok] + s_par]
            b_full = kspace[:, ls[ok], :, ps[ok]]
            for s_col in range(-2, 3):
                a = a_full[:, max(0, s_col):a_full.shape[1] + min(0, s_col), :]
                b = b_full[:, max(0, -s_col):b_full.shape[1] + min(0, -s_col), :]
                e = np.sqrt(float((np.abs(a - b) ** 2).sum())
                            / max(float((np.abs(b) ** 2).sum()), 1e-30))
                if e < best[3]:
                    best = (s_lin, s_par, s_col, e)
    s_lin, s_par, s_col, e = best
    if e > 0.05:
        raise RuntimeError(f"3D GRAPPA output failed to register to the input "
                           f"grid (best rel err {e:.3f})")
    if s_lin or s_par or s_col:
        print(f"  3D GRAPPA: registered output grid "
              f"(Lin {s_lin:+d}, Par {s_par:+d}, Col {s_col:+d})")
        out = np.roll(out, (-s_col, -s_lin, -s_par), axis=(0, 1, 3))
    out[:, li, :, pi] = kspace[:, li, :, pi]
    return out


def grappa_recon_slice(sig, cal, grappa_factor, use_cpu=False, device_id=0):
    """
    Run 2D GRAPPA on a single (Col, Lin, Cha) slice using gGRAPPA.
    sig and cal are numpy arrays; returns reconstructed numpy array of same shape.
    device_id: CUDA device index (ignored when use_cpu=True).
    """
    use_cuda = not use_cpu and torch.cuda.is_available()
    target_col, target_lin, target_cha = sig.shape

    # (Col, Lin, Cha) → (Cha, Lin, 1, Col)
    sig_t = torch.from_numpy(sig).permute(2, 1, 0).unsqueeze(2).contiguous()
    cal_t = torch.from_numpy(cal).permute(2, 1, 0).unsqueeze(2).contiguous()

    pad_cfg = (2, 2, 0, 0, 4, 4, 0, 0)  # (kx, kz, ky, ch) in reverse F.pad order
    sig_p = F.pad(sig_t, pad_cfg)
    cal_p = F.pad(cal_t, pad_cfg)

    ctx = torch.cuda.device(device_id) if use_cuda else contextlib.nullcontext()
    with ctx:
        res_t, _ = GRAPPA_Recon(
            sig_p, cal_p,
            af=[grappa_factor, 1],
            kernel_size=(5, 1, 5),
            cuda=use_cuda,
            quiet=True,
        )
    # (Cha, Lin, 1, Col) → (Col, Lin, Cha)
    res = res_t.cpu().numpy()[:, :, 0, :].transpose(2, 1, 0)

    # gGRAPPA valid-convolution may shrink Lin/Col by a few samples.
    # Centre-crop or zero-pad to restore the original input shape.
    r_col, r_lin, _ = res.shape
    if r_col != target_col or r_lin != target_lin:
        out = np.zeros((target_col, target_lin, target_cha), dtype=res.dtype)
        dx = target_col - r_col
        dy = target_lin - r_lin
        src_x0 = max(0, -dx // 2);  src_x1 = src_x0 + min(r_col, target_col)
        tar_x0 = max(0,  dx // 2);  tar_x1 = tar_x0 + (src_x1 - src_x0)
        src_y0 = max(0, -dy // 2);  src_y1 = src_y0 + min(r_lin, target_lin)
        tar_y0 = max(0,  dy // 2);  tar_y1 = tar_y0 + (src_y1 - src_y0)
        out[tar_x0:tar_x1, tar_y0:tar_y1, :] = res[src_x0:src_x1, src_y0:src_y1, :]
        return align_grappa_output(out, sig, lin_axis=1)
    return align_grappa_output(res, sig, lin_axis=1)


def quaternion_to_matrix(quat):
    """
    Convert a Siemens-style quaternion [w, x, y, z] to a 3x3 rotation matrix.

    This is the raw algebraic form used by the TSE pipeline (no scipy dependency).
    For 3D MPRAGE use ``get_affine_from_twix`` which uses scipy's Rotation class.

    Args:
        quat: array-like of length 4, ordered [w, x, y, z]

    Returns:
        np.ndarray of shape (3, 3)
    """
    w, x, y, z = quat
    return np.array([
        [1 - 2*y*y - 2*z*z,  2*x*y - 2*z*w,      2*x*z + 2*y*w],
        [2*x*y + 2*z*w,       1 - 2*x*x - 2*z*z,  2*y*z - 2*x*w],
        [2*x*z - 2*y*w,       2*y*z + 2*x*w,       1 - 2*x*x - 2*y*y],
    ])


def get_affine_from_twix_2d(twix, n_col, n_lin, n_sli, voxel_spacing):
    """
    Build a RAS NIfTI affine for a 2D multi-slice acquisition (e.g. TSE).

    Unlike ``get_affine_from_twix`` (which handles 3D partitions), this function
    uses the mean position across all acquired slice positions as the geometric
    centre of the volume.  The NIfTI voxel axes are ordered (Lin, Col, Sli)
    because the calling code transposes the image array as
    ``img_rss.transpose(1, 0, 2)`` before saving.

    Args:
        twix:          mapVBVD object (post-squeeze).
        n_col:         Number of readout samples (Col).
        n_lin:         Number of phase-encode lines (Lin).
        n_sli:         Number of slices in the final volume.
        voxel_spacing: Tuple (dx_readout, dy_phase, dz_slice) in mm.

    Returns:
        4×4 affine matrix (RAS convention) or ``None`` on failure.
    """
    try:
        image = twix.image
        if not hasattr(image, 'slicePos'):
            print("Warning: slicePos not found in image data.")
            return None

        sp = image.slicePos
        if sp is None or sp.shape[0] == 0:
            return None

        # Rotation matrix from the first slice's quaternion (constant across slices)
        row0 = sp[0]
        pos_lps_row0 = row0[:3]
        quat = row0[3:7]
        R_siemens = quaternion_to_matrix(quat)

        # LPS → RAS flip (negate L and P axes)
        T_lps = np.diag([-1.0, -1.0, 1.0])
        R_ras = T_lps @ R_siemens

        dx, dy, dz = voxel_spacing

        # Build the 3×3 rotation part.
        # Siemens col0 = phase-encode (Lin), col1 = readout (Col), col2 = slice-normal.
        # After transpose(1,0,2) the NIfTI axes are: dim0=Lin(phase), dim1=Col(read), dim2=Sli.
        # So affine col0 ↔ phase direction, col1 ↔ readout direction, col2 ↔ slice direction.
        A_rot = np.eye(3)
        A_rot[:, 0] = R_ras[:, 0] * dy   # phase-encode (Lin) → NIfTI dim 0
        A_rot[:, 1] = -R_ras[:, 1] * dx  # readout (Col)      → NIfTI dim 1 (sign flip)
        A_rot[:, 2] = R_ras[:, 2] * dz   # slice-normal       → NIfTI dim 2

        # Use the mean of all slice positions as the geometric volume centre.
        pos_all_lps = sp[:, :3]
        center_lps = np.mean(pos_all_lps, axis=0)
        center_ras = T_lps @ center_lps

        # Compute origin: voxel (0, 0, 0) position in RAS space.
        # Volume centre index: ((n_lin-1)/2, (n_col-1)/2, (n_sli-1)/2).
        v_center = np.array([(n_lin - 1) / 2.0, (n_col - 1) / 2.0, (n_sli - 1) / 2.0])
        origin = center_ras - A_rot @ v_center

        affine = np.eye(4)
        affine[:3, :3] = A_rot
        affine[:3, 3] = origin
        return affine

    except Exception as e:
        print(f"Error calculating 2D affine: {e}")
        return None


def interleave_segments(kspace_data, dims):
    """
    Combine multi-segment TSE k-space by summing over the Seg dimension.

    Sums over the Seg axis first (on the original memory layout), then
    transposes the smaller result to (Col, Cha, Lin, Sli).  For 300+ segments
    this avoids materialising a full (Seg, Col, Cha, Lin, Sli) transposed copy
    before summing — peak memory is reduced to ~(1/Seg) of the naive approach.

    Args:
        kspace_data: Raw k-space array whose dimension order is described by ``dims``.
        dims:        List of dimension name strings matching ``kspace_data.shape``
                     (e.g. the output of ``list(twix.image.sqzDims)``).

    Returns:
        np.ndarray of shape (Col, Cha, Lin, Sli), contiguous float32/complex64.
    """
    seg_idx = dims.index('Seg')

    # Sum over Seg in the original layout — no transposed copy of the full array.
    summed = np.sum(kspace_data, axis=seg_idx)   # shape: dims minus Seg

    remaining_dims = [d for d in dims if d != 'Seg']
    perm = [remaining_dims.index(d) for d in ('Col', 'Cha', 'Lin', 'Sli')]
    return np.ascontiguousarray(summed.transpose(*perm))


def reorder_slices_interleaved(kspace_combined):
    """
    Interleave two halves of a slice-dimension to recover anatomical ordering.

    Multi-segment TSE sequences often acquire slices in two passes:
    the second half of the raw array (indices ``half…N-1``) contains the
    even anatomical positions, and the first half (``0…half-1``) contains
    the odd anatomical positions.  This function reconstructs the correct
    spatial order.

    Output slice layout::

        out[..., i*2]     = kspace[..., half + i]   # even anatomical position
        out[..., i*2 + 1] = kspace[..., i]          # odd  anatomical position

    Args:
        kspace_combined: Array with slice as the **last** axis, shape (..., N).

    Returns:
        Reordered array of the same shape.
    """
    n_slices = kspace_combined.shape[-1]
    half = n_slices // 2
    src = np.empty(n_slices, dtype=np.intp)
    src[0::2] = np.arange(half, half + half)
    src[1::2] = np.arange(half)
    return kspace_combined[..., src]


def reconstruct_2d_rss(kspace_col_cha_lin_sli, auto_scale=True, target_max=1000.0):
    """
    Reconstruct a 2D multi-slice k-space volume to a magnitude image via FFT + RSS.

    Performs centred 1D IFFTs along the readout (Col, axis 0) and phase-encode
    (Lin, axis 2) directions, then combines channels by root-sum-of-squares.

    Args:
        kspace_col_cha_lin_sli: Complex array of shape (Col, Cha, Lin, Sli).
        auto_scale:             If True, scale the k-space so that the centre
                                slice peaks at ``target_max`` (avoids integer
                                overflow when saving NIfTI).
        target_max:             Target peak intensity for auto-scaling.

    Returns:
        img_rss: Real-valued array of shape (Col, Lin, Sli) — un-transposed.
        scale:   The scaling factor that was applied (1.0 if auto_scale=False).
    """
    kspace = kspace_col_cha_lin_sli.copy()

    if auto_scale:
        n_sli = kspace.shape[-1]
        ks_center = kspace[..., n_sli // 2]
        img_c = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(ks_center, axes=0), axis=0), axes=0)
        img_c = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(img_c, axes=2), axis=2), axes=2)
        rss_c = np.sqrt(np.sum(np.abs(img_c) ** 2, axis=1))
        max_val = np.max(rss_c)
        scale = target_max / max_val if max_val > 0 else 1.0
        kspace = kspace * scale
    else:
        scale = 1.0

    # Readout IFFT (axis 0 = Col)
    img = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(kspace, axes=0), axis=0), axes=0)
    # Phase-encode IFFT (axis 2 = Lin)
    img = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(img, axes=2), axis=2), axes=2)

    # RSS over channels (axis 1 = Cha) → (Col, Lin, Sli)
    img_rss = np.sqrt(np.sum(np.abs(img) ** 2, axis=1))
    return img_rss, scale


def resize_kspace_to_target(res, target_col, target_cha, target_lin):
    """
    Centre-pad or centre-crop a reconstructed (Col, Cha, Lin) slice to a target shape.

    Args:
        res:        Complex numpy array of shape (r_col, r_cha, r_lin).
        target_col: Desired number of readout samples.
        target_cha: Number of channels (must match; no interpolation performed).
        target_lin: Desired number of phase-encode lines.

    Returns:
        Array of shape (target_col, target_cha, target_lin).
    """
    r_col, r_cha, r_lin = res.shape
    if r_col == target_col and r_lin == target_lin:
        return res

    out = np.zeros((target_col, target_cha, target_lin), dtype=res.dtype)

    dx = target_col - r_col
    dy = target_lin - r_lin

    src_x0 = max(0, -dx // 2);  src_x1 = src_x0 + min(r_col, target_col)
    tar_x0 = max(0,  dx // 2);  tar_x1 = tar_x0 + (src_x1 - src_x0)

    src_y0 = max(0, -dy // 2);  src_y1 = src_y0 + min(r_lin, target_lin)
    tar_y0 = max(0,  dy // 2);  tar_y1 = tar_y0 + (src_y1 - src_y0)

    out[tar_x0:tar_x1, :, tar_y0:tar_y1] = res[src_x0:src_x1, :, src_y0:src_y1]
    return out


def grappa_recon_slice_tse(sig, cal, grappa_factor, use_cpu=False, device_id=0):
    """
    Run 2D GRAPPA on a single TSE slice using the (Col, Cha, Lin) layout.

    This is the TSE counterpart of ``grappa_recon_slice`` (which uses the
    MPRAGE layout ``(Col, Lin, Cha)``).  The result is automatically resized
    to match the input shape via ``resize_kspace_to_target``.

    Args:
        sig:           Complex numpy array of shape (Col, Cha, Lin).
        cal:           Complex numpy array of shape (Col, Cha, Lin) — ACS data.
        grappa_factor: Integer acceleration factor R.
        use_cpu:       If True, forces CPU execution (no CUDA).
        device_id:     CUDA device index (ignored when use_cpu=True).

    Returns:
        Complex numpy array of shape (Col, Cha, Lin).
    """
    use_cuda = not use_cpu and torch.cuda.is_available()
    target_col, target_cha, target_lin = sig.shape

    # (Col, Cha, Lin) → (Cha, Lin, 1, Col)
    sig_t = torch.from_numpy(sig).permute(1, 2, 0).unsqueeze(2).contiguous()
    cal_t = torch.from_numpy(cal).permute(1, 2, 0).unsqueeze(2).contiguous()

    pad_cfg = (2, 2, 0, 0, 4, 4, 0, 0)
    sig_p = F.pad(sig_t, pad_cfg)
    cal_p = F.pad(cal_t, pad_cfg)

    ctx = torch.cuda.device(device_id) if use_cuda else contextlib.nullcontext()
    with ctx:
        res_t, _ = GRAPPA_Recon(
            sig_p, cal_p,
            af=[grappa_factor, 1],
            kernel_size=(5, 1, 5),
            cuda=use_cuda,
            quiet=True,
        )

    # (Cha, Lin, 1, Col) → (Col, Cha, Lin)
    res = res_t.cpu().numpy()[:, :, 0, :].transpose(2, 0, 1)
    res = resize_kspace_to_target(res, target_col, target_cha, target_lin)
    return align_grappa_output(res, sig, lin_axis=2)


def is_space_sequence(twix):
    """True if the TWIX object is a Siemens SPACE (3D variable-flip-angle TSE)
    acquisition.

    Detected from the sequence binary, not the protocol name:
    ``Config.SequenceFileName`` ends with ``tse_vfl`` and/or
    ``Config.SequenceString`` starts with ``spc``.
    """
    try:
        cfg = twix.hdr.Config
        seq_file = str(cfg.get('SequenceFileName', '') if hasattr(cfg, 'get')
                       else getattr(cfg, 'SequenceFileName', '')).lower()
        seq_str = str(cfg.get('SequenceString', '') if hasattr(cfg, 'get')
                      else getattr(cfg, 'SequenceString', '')).lower()
    except Exception:
        return False
    return seq_file.endswith('tse_vfl') or seq_str.startswith('spc')


def is_tof_sequence(twix):
    """True if the TWIX object is a Siemens TOF (fl_tof, TONE-ramped 3D
    FLASH) acquisition.

    Detected from the sequence binary (``Config.SequenceFileName`` ends with
    ``fl_tof``, e.g. ``%SiemensSeq%\\fl_tof``), not from the slab count: a
    single-slab TOF has no Sli dimension and looks like an MPRAGE by dims
    alone, yet still needs the slab pipeline (lPartitions FFT grid,
    slice-oversampling crop, per-slab affine convention).
    """
    try:
        cfg = twix.hdr.Config
        seq_file = str(cfg.get('SequenceFileName', '') if hasattr(cfg, 'get')
                       else getattr(cfg, 'SequenceFileName', '')).lower()
    except Exception:
        return False
    return seq_file.replace('/', '\\').split('\\')[-1] == 'fl_tof'


def load_coil_correction_factors(dat_path):
    """Parse per-receive-channel k-space scaling factors from a Siemens TWIX
    (.dat) XProtocol header.

    The scanner stores raw ADC data *without* these factors; ICE applies them
    in its ChannelScalingFunctor.  They live in the ``CoilSelectInfo`` array,
    one record per channel::

        { { "R01" } { dFFTScale } { dRawDataCorrectionFactorRe } { dRawDataCorrectionFactorIm } }

    Returns ``{'ids': [str], 'fft': float64[n], 're': float64[n],
    'im': float64[n]}`` in header (channel) order, or ``None`` if absent.
    The block appears twice (an identical functor copy); only the first is used.
    """
    import re as _re
    try:
        with open(dat_path, 'rb') as f:
            txt = f.read(60_000_000).decode('latin-1', errors='ignore')
    except OSError:
        return None
    start = txt.find('CoilSelectInfo')
    if start < 0:
        return None
    rec = _re.compile(
        r'\{\s*\{\s*"([^"]+)"\s*\}\s*'      # CoilElementID
        r'\{\s*([-\d.eE]+)\s*\}\s*'         # dFFTScale
        r'\{\s*([-\d.eE]+)\s*\}\s*'         # dRawDataCorrectionFactorRe
        r'\{\s*([-\d.eE]+)\s*\}\s*\}')      # dRawDataCorrectionFactorIm
    ids, fft, re_, im_ = [], [], [], []
    seen = set()
    for m in rec.finditer(txt[start:start + 200_000]):
        cid = m.group(1)
        if cid in seen:
            break
        seen.add(cid)
        ids.append(cid)
        fft.append(float(m.group(2)))
        re_.append(float(m.group(3)))
        im_.append(float(m.group(4)))
    if not ids:
        return None
    return {'ids': ids,
            'fft': np.asarray(fft, dtype=np.float64),
            're': np.asarray(re_, dtype=np.float64),
            'im': np.asarray(im_, dtype=np.float64)}


def coil_correction_vector(factors):
    """Per-channel factors from :func:`load_coil_correction_factors` as a dict
    ``{'fft': float32[n], 'gain': complex64[n]}``.

    ICE applies them in two separate functors:
      * ChannelScaling        -- ``dFFTScale`` on EVERY line of each channel;
      * Scaling4DynamicGainSwitch -- ``dRawDataCorrectionFactorRe + i*Im`` only
        on lines whose MDH carries the RAWDATACORRECTION flag (k-space centre
        acquired at reduced receiver gain).
    """
    if factors is None:
        return None
    return {'fft': factors['fft'].astype(np.float32),
            'gain': (factors['re'] + 1j * factors['im']).astype(np.complex64)}


def apply_coil_correction(arr, cha_axis, vec):
    """Multiply k-space ``arr`` by per-channel complex factor ``vec`` along
    ``cha_axis``.  ``vec=None`` is a no-op.  Raises if lengths mismatch."""
    if vec is None:
        return arr
    vec = np.asarray(vec)
    if arr.shape[cha_axis] != vec.shape[0]:
        raise ValueError(
            f"coil correction has {vec.shape[0]} channels but k-space has "
            f"{arr.shape[cha_axis]} on axis {cha_axis}")
    shape = [1] * arr.ndim
    shape[cha_axis] = vec.shape[0]
    return (arr * vec.reshape(shape)).astype(arr.dtype if np.iscomplexobj(arr) else np.complex64)


def load_image_scale_factors(dat_path):
    """Read the ICE image-intensity scale parameters from a TWIX header.

    Returns dict with 'ima_scale' (ImaScaleFactor / GlobalImageScaleFactor),
    'overall' (dOverallImageScaleFactor), 'overall_corr'
    (dOverallImageScaleCorrectionFactor); missing entries are None.
    """
    import re as _re
    try:
        with open(dat_path, 'rb') as f:
            txt = f.read(60_000_000).decode('latin-1', errors='ignore')
    except OSError:
        return {}
    def grab(name):
        m = _re.search(r'<ParamDouble\."' + name + r'">\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', txt)
        if not m:
            return None
        body = _re.sub(r'<[^>]*>\s*[^\s{}]*', ' ', m.group(1))   # drop <Precision> n, <Default> x
        nums = _re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+', body)
        return float(nums[-1]) if nums else None
    return {'ima_scale': grab('ImaScaleFactor') or grab('GlobalImageScaleFactor'),
            'overall': grab('dOverallImageScaleFactor'),
            'overall_corr': grab('dOverallImageScaleCorrectionFactor')}


# ---------------------------------------------------------------------------
# Siemens raw-data (k-space apodization) filter
# ---------------------------------------------------------------------------

def raw_filter_window(n, slope_256, n_ref=256):
    """1-D raised-cosine (Tukey) k-space apodization window, DC-centred.

    Flat (==1) passband in the middle with a raised-cosine roll-off to 0 over
    ``slope = round(slope_256 * n / n_ref)`` samples at each edge.  Reproduces
    the Siemens raw-data filter edge taper (``sRawFilter.lSlope_256``).
    """
    n = int(n)
    if n <= 1 or slope_256 <= 0:
        return np.ones(max(n, 0), dtype=np.float32)
    slope = int(round(slope_256 * n / n_ref))
    slope = max(0, min(slope, n // 2))
    w = np.ones(n, dtype=np.float32)
    if slope > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, slope + 1) / (slope + 1)))
        w[:slope] = ramp
        w[-slope:] = ramp[::-1]
    return w.astype(np.float32)


def apply_raw_filter(kspace, axes, slope_256, n_ref=256):
    """Apply the separable Siemens raw-data apodization along ``axes`` of a
    DC-centred k-space array.  No-op if ``slope_256 <= 0`` or ``axes`` empty."""
    if not axes or slope_256 <= 0:
        return kspace
    out = kspace
    for ax in axes:
        w = raw_filter_window(out.shape[ax], slope_256, n_ref)
        shape = [1] * out.ndim
        shape[ax] = out.shape[ax]
        out = out * w.reshape(shape)
    return out.astype(np.complex64)


def detect_raw_filter(twix):
    """Read ``sRawFilter`` (``ucOn``, ``lSlope_256``) from MeasYaps.
    Returns ``{'on': bool, 'slope_256': int}``."""
    try:
        my = twix.hdr.get('MeasYaps', {})
        on = my.get(('sRawFilter', 'ucOn'))
        slope = my.get(('sRawFilter', 'lSlope_256'))
        on_b = bool(int(on, 16) if isinstance(on, str) else int(on or 0))
        return {'on': on_b, 'slope_256': int(slope) if slope is not None else 0}
    except Exception:
        return {'on': False, 'slope_256': 0}


def acs_bias_map(calib_clchap, out_shape, lin_center_offset, sigma_vox=12.0):
    """Smooth receive-shading map from the ACS/refscan k-space.

    calib_clchap: (Col, Lin, Cha, Par) refscan k-space (compacted Lin block).
    out_shape:    (n_col, n_lin, n_par) of the image grid the map must match.
    lin_center_offset: index of the k-space centre line WITHIN the calib Lin
                  axis (e.g. centerLin - skipLin), so the low-res block can be
                  embedded at the image grid's Lin centre.
    Returns a positive float32 (Col, Lin, Par) map, mean-normalised to 1 over
    its bright half.  Dividing the RSS image by this map approximates the
    Siemens prescan-normalize shading correction (without the body-coil ref).
    """
    from scipy.ndimage import gaussian_filter
    n_col, n_lin, n_par = out_shape

    def _fit(arr, axis, target, start=None):
        """Centre-crop or centre-embed *arr* along *axis* to length *target*."""
        cur = arr.shape[axis]
        if cur == target:
            return arr
        if cur > target:                      # crop (e.g. slab oversampling)
            lo = (cur - target) // 2 if start is None else start
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(lo, lo + target)
            return arr[tuple(sl)]
        shape = list(arr.shape); shape[axis] = target
        out = np.zeros(shape, dtype=arr.dtype)
        lo = (target - cur) // 2 if start is None else start
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(lo, lo + cur)
        out[tuple(sl)] = arr
        return out

    k = calib_clchap.astype(np.complex64)
    k = _fit(k, 0, n_col)
    k = _fit(k, 1, n_lin, start=n_lin // 2 - int(lin_center_offset))
    k = _fit(k, 3, n_par)
    img = np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(k, axes=(0, 1, 3)), axes=(0, 1, 3)),
        axes=(0, 1, 3))
    rss = np.sqrt((np.abs(img) ** 2).sum(axis=2)).astype(np.float32)
    m = gaussian_filter(rss, sigma_vox)
    m /= np.mean(m[m > np.percentile(m, 50)])
    floor = 0.05 * m.max()
    return np.maximum(m, floor).astype(np.float32)


def n4_bias_field(mag, shrink=4, mask='otsu', mask_pct=40.0):
    """Multiplicative N4 bias field of a magnitude volume, on ``mag``'s grid.

    mask: 'otsu' (SimpleITK Otsu foreground; fine for MPRAGE-like contrast)
          or 'percentile' (voxels above the ``mask_pct``-th percentile of the
          non-zero intensities).  TOF needs 'percentile': with bright vessels
          on a dark background Otsu lands in the wrong place and N4 then
          under-corrects the intensity falloff.
    Returns a positive float32 array; ``mag / field`` is the corrected image.
    Raises ImportError without SimpleITK.
    """
    import SimpleITK as sitk
    mag = np.ascontiguousarray(mag.astype(np.float32))
    im = sitk.GetImageFromArray(mag)
    if mask == 'percentile':
        nz = mag[mag > 0]
        thr = np.percentile(nz, mask_pct) if nz.size else 0.0
        msk = sitk.GetImageFromArray((mag > thr).astype(np.uint8))
        msk.CopyInformation(im)
    elif mask == 'otsu':
        msk = sitk.OtsuThreshold(im, 0, 1, 200)
    else:
        raise ValueError(f"unknown N4 mask mode {mask!r}")
    small = sitk.Shrink(im, [shrink] * 3)
    msmall = sitk.Shrink(msk, [shrink] * 3)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.Execute(small, msmall)
    logf = n4.GetLogBiasFieldAsImage(im)
    field = sitk.GetArrayFromImage(sitk.Exp(logf)).astype(np.float32)
    return np.maximum(field, 1e-6)


def n4_bias_correct(mag, shrink=4, mask='otsu', mask_pct=40.0):
    """SimpleITK N4 bias-field correction of a magnitude volume (any grid).
    Returns the corrected volume (float32); raises ImportError without sitk.
    See ``n4_bias_field`` for the mask modes."""
    field = n4_bias_field(mag, shrink=shrink, mask=mask, mask_pct=mask_pct)
    return (np.asarray(mag, dtype=np.float32) / field).astype(np.float32)
