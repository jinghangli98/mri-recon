"""Iterative Cartesian reconstruction for acquired Siemens CS data."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .utils import ifft_readout
from .progress import pbar, enabled as progress_enabled

_MAX_VIRTUAL_COILS = 16
_BART_UNSET = object()
_BART = _BART_UNSET
_BART_MAPS_CACHE = {}          # (fingerprint, shape, cw, crop, ...) -> (cc_mat, maps)


def _vol_fingerprint(a):
    """Cheap content hash of a k-space volume for the maps cache.
    Array addresses may be reused across volumes. Hash the calibration centre and a
    strided sample of the rest instead (~0.2 s on a 13 GB volume).
    """
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(a.shape).encode()); h.update(str(a.dtype).encode())
    cl, cp = a.shape[1] // 2, a.shape[2] // 2
    h.update(np.ascontiguousarray(a[:, max(0, cl - 12):cl + 12,
                                    max(0, cp - 12):cp + 12]).tobytes())
    h.update(np.ascontiguousarray(a[::7, ::5, ::3, ::2]).tobytes())
    return h.hexdigest()
_BART_GPU_BROKEN = False       # set once `pics -g` aborts; later solves go CPU


def sigpy_available():
    """Return True if sigpy can be imported (optional dependency)."""
    try:
        import sigpy  # noqa: F401
        return True
    except Exception:
        return False


def bart_available():
    """Find BART via BART_PATH, a local build, or PATH."""
    global _BART
    if _BART is not _BART_UNSET:
        return _BART
    for cand in (os.environ.get('BART_PATH'),
                 os.path.expanduser('~/bart-src/bart'),
                 'bart'):
        if not cand:
            continue
        path = shutil.which(cand) or (
            cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None)
        if not path:
            continue
        try:
            subprocess.run([path, 'version'], capture_output=True, timeout=10,
                           check=True)
        except Exception:
            continue
        _BART = path
        return path
    _BART = None
    return None


def _writecfl(name, arr):
    dims = list(arr.shape) + [1] * (16 - arr.ndim)
    with open(name + '.hdr', 'w') as f:
        f.write('# Dimensions\n' + ' '.join(map(str, dims)) + '\n')
    arr.astype(np.complex64).ravel(order='F').tofile(name + '.cfl')


def _readcfl(name):
    with open(name + '.hdr') as f:
        f.readline()
        dims = [int(d) for d in f.readline().split()]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return np.fromfile(name + '.cfl', np.complex64).reshape(dims, order='F')


_BART_ITER_RE = re.compile(r'^\s*#It\s+(\d+)\b')


class BartGpuError(RuntimeError):
    """``pics -g`` itself failed (as opposed to cc/caldir or a full disk)."""


def _rm_cfl(tmp, name):
    """Delete a BART .cfl/.hdr pair as soon as it is no longer needed: the
    full-coil k-space of a 1-slab TOF or 0.55 mm MP2RAGE is ~13 GB per copy,
    and several workers share the local temp disk."""
    for ext in ('.cfl', '.hdr'):
        try:
            os.remove(os.path.join(tmp, name + ext))
        except FileNotFoundError:
            pass


def _bart_run(bart, workdir, *args, gpu=None, progress=None):
    """Run one BART command in ``workdir``.

    ``progress=(desc, total)`` streams the command's stderr and drives a
    progress bar from BART's per-iteration ``#It NNN: <residual>`` lines
    (printed by the FISTA/ADMM solvers at debug level >= 5, so the caller
    must pass ``-d5`` for those to appear). Without it the command runs
    silently and only its stderr tail is reported on failure.
    """
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(os.cpu_count())
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)

    def _unpin():
        # the parent recon process (torch) pins CPU affinity; without this
        # the child inherits a 1-core mask and ecalib runs ~10x slower
        try:
            os.sched_setaffinity(0, range(os.cpu_count()))
        except Exception:
            pass

    if progress is None:
        r = subprocess.run([bart, *args], cwd=workdir, capture_output=True,
                           text=True, env=env, preexec_fn=_unpin)
        if r.returncode != 0:
            raise RuntimeError(f"bart {args[0]}: {r.stderr.strip()[-400:]}")
        return None

    desc, total = progress
    # BART 0.9 prints the ``#It`` lines on STDOUT (errors go to stderr), so
    # both streams are merged and parsed.
    proc = subprocess.Popen([bart, *args], cwd=workdir, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace', preexec_fn=_unpin)
    tail = []
    n_it = 0
    with pbar(total=total, desc=desc, unit='it') as bar:
        for line in proc.stdout:
            m = _BART_ITER_RE.match(line)
            if m:
                # BART counts from 0; show completed iterations.
                n_it = int(m.group(1)) + 1
                bar.update(min(n_it, total) - bar.n)
            else:
                tail.append(line)
                del tail[:-60]
        proc.stdout.close()
        rc = proc.wait()
        if rc == 0 and bar.n < total:
            bar.update(total - bar.n)      # converged early (-e / tolerance)
    if rc != 0:
        raise RuntimeError(f"bart {args[0]}: {''.join(tail).strip()[-400:]}")
    return n_it    # iterations actually run (fewer than -i if BART stopped early)


def _bart_recon_3d(vol_full, eff, lamda, iters, calib_width, espirit_crop,
                   device_id, use_cpu, log, calib_vol=None,
                   return_complex=False):
    """Joint 3D l1-wavelet PICS via the BART binary.

    Estimate coil maps from the fully sampled center of the acquired volume.
    ``calib_vol``: optional k-space (same shape as ``vol_full``) to take the
    coil-compression matrix and coil maps from instead of ``vol_full``. Used
    for MP2RAGE, where INV1 and INV2 must be reconstructed with ONE set of
    maps (from INV2) so their complex images keep the phase relation the
    UNI combination depends on; the readout recentring shift is then taken
    from ``calib_vol`` too so both inversions get the same linear phase.
    ``return_complex``: return the complex SENSE image instead of |.|.
    """
    bart = bart_available()
    n_spatial = float(np.prod(vol_full.shape[:3]))
    src = vol_full if calib_vol is None else calib_vol
    if src.shape != vol_full.shape:
        raise ValueError(f"calib_vol shape {src.shape} != data shape "
                         f"{vol_full.shape}")
    # BART's centred-FFT convention puts DC at N/2.  With an asymmetric
    # (partial) echo the k-space centre sits well off the middle of the
    # zero-padded readout axis (e.g. column 93 of 320 for a 0.79 asymmetric
    # echo).  Locate it from the data and roll the readout axis to N/2.
    # This centers the calibration box on the measured signal.
    n_col = vol_full.shape[0]
    cl, cp = vol_full.shape[1] // 2, vol_full.shape[2] // 2
    prof = np.abs(src[:, max(0, cl - 8):cl + 8,
                      max(0, cp - 8):cp + 8, :]).sum(axis=(1, 2, 3))
    col_shift = n_col // 2 - int(np.argmax(prof))
    if os.environ.get('MRI_RECON_BART_RECENTER', '1') == '0':   # A/B escape hatch
        col_shift = 0
    if col_shift:
        log(f"      readout k-space centre at column {n_col // 2 - col_shift} "
            f"of {n_col}; rolling by {col_shift:+d} for BART")
    _roll = (lambda a: np.roll(a, col_shift, axis=0)) if col_shift else (lambda a: a)
    # BART's ecalib -c semantics are harsher than sigpy's crop: 0.95 (the
    # sigpy-calibrated CLI default) cuts low-signal anatomy (face) out of the
    # map support and makes near-threshold voxels flip between neighbouring
    # slices (axial intensity flicker). Clamp to BART's validated default 0.8.
    bart_crop = min(float(espirit_crop), 0.8)
    # 'caldir' = direct low-res maps from the calibration centre: no
    # eigenvalue support cropping (full face coverage, no slice flicker) and
    # seconds instead of ~33 min of dense-input ecalib per volume.
    calib_tool = os.environ.get('MRI_RECON_BART_CALIB', 'caldir')
    key = (_vol_fingerprint(src), src.shape,
           calib_width, bart_crop, calib_tool, col_shift)
    compress = vol_full.shape[-1] > _MAX_VIRTUAL_COILS
    tmp = tempfile.mkdtemp(prefix='bart_cs_')
    try:
        cached = _BART_MAPS_CACHE.get(key)
        if cached is None:
            _writecfl(os.path.join(tmp, 'source'), _roll(src))
            if compress:
                _bart_run(bart, tmp, 'cc', '-M', 'source', 'ccmat')
                _bart_run(bart, tmp, 'ccapply', '-p',
                          str(_MAX_VIRTUAL_COILS), 'source', 'ccmat',
                          'source_cc')
                _rm_cfl(tmp, 'source')
            else:
                os.rename(os.path.join(tmp, 'source.cfl'),
                          os.path.join(tmp, 'source_cc.cfl'))
                os.rename(os.path.join(tmp, 'source.hdr'),
                          os.path.join(tmp, 'source_cc.hdr'))
            t0 = time.time()
            if calib_tool == 'caldir':
                _bart_run(bart, tmp, 'caldir', str(calib_width),
                          'source_cc', 'maps')
            else:
                _bart_run(bart, tmp, 'ecalib', '-r', str(calib_width),
                          '-m', '1', '-c', str(bart_crop), 'source_cc', 'maps')
            log(f"      BART {calib_tool} done ({time.time() - t0:.0f}s; "
                f"cached for later volumes)")
            cc_mat = (_readcfl(os.path.join(tmp, 'ccmat'))
                      if compress else None)
            maps = _readcfl(os.path.join(tmp, 'maps'))
            _rm_cfl(tmp, 'source_cc')
            if len(_BART_MAPS_CACHE) > 3:
                _BART_MAPS_CACHE.clear()
            _BART_MAPS_CACHE[key] = (cc_mat, maps)
        else:
            cc_mat, maps = cached
            if cc_mat is not None:
                _writecfl(os.path.join(tmp, 'ccmat'), cc_mat)
            _writecfl(os.path.join(tmp, 'maps'), maps)
        masked = _roll(vol_full * eff[None, :, :, None])
        _writecfl(os.path.join(tmp, 'ksp'), masked)
        del masked
        # Explicit sampling pattern: without it pics infers "unsampled" from
        # zeros, so never-acquired readout rows (asymmetric-echo zero-pad)
        # get wavelet-filled with near-Nyquist content -> period-2 slice
        # flicker along readout. Marking them as sampled pins them to their
        # measured zeros, matching the input volume's zero-fill.
        row_nz = _roll(np.abs(vol_full).sum(axis=(1, 2, 3)) > 0)
        pat = (row_nz[:, None, None] & eff[None]).astype(np.complex64)
        _writecfl(os.path.join(tmp, 'pat'), pat)
        if compress:
            _bart_run(bart, tmp, 'ccapply', '-p', str(_MAX_VIRTUAL_COILS),
                      'ksp', 'ccmat', 'ksp_cc')
            _rm_cfl(tmp, 'ksp')
        else:
            os.rename(os.path.join(tmp, 'ksp.cfl'),
                      os.path.join(tmp, 'ksp_cc.cfl'))
            os.rename(os.path.join(tmp, 'ksp.hdr'),
                      os.path.join(tmp, 'ksp_cc.hdr'))
        # -d5 makes the solver print one "#It NNN" line per iteration on
        # stderr, which _bart_run turns into a progress bar.
        pics = ['pics', '-d5', '-l1', '-r', str(lamda), '-i', str(iters),
                '-e', '-S', '-p', 'pat']
        gpu = None
        if not use_cpu:
            pics.append('-g')
            gpu = int(device_id) if device_id else 0
        t0 = time.time()
        try:
            n_it = _bart_run(bart, tmp, *pics, 'ksp_cc', 'maps', 'rec', gpu=gpu,
                             progress=('    BART pics', int(iters)))
        except Exception as e:
            if gpu is not None:
                raise BartGpuError(str(e)) from e
            raise
        log(f"      BART pics done ({time.time() - t0:.0f}s, "
            f"{n_it if n_it else '?'} of {int(iters)} iterations)")
        rec = _readcfl(os.path.join(tmp, 'rec'))
        # BART's unitary FFT is sqrt(N) brighter than the repo's numpy IFFT
        if return_complex:
            return (rec / np.sqrt(n_spatial)).astype(np.complex64)
        return (np.abs(rec) / np.sqrt(n_spatial)).astype(np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _normalize_for_sigpy(data):
    """Scale one problem to unit peak magnitude for absolute L1 weights."""
    scale = float(np.abs(data).max())
    if scale == 0:
        scale = 1.0
    return (data / scale).astype(np.complex64), scale


def _sp_device(device_id, use_cpu):
    import sigpy as sp
    if use_cpu:
        return sp.Device(-1)
    try:
        return sp.Device(int(device_id) if device_id is not None else 0)
    except Exception:
        return sp.Device(-1)


def _compress_coils(ksp_cha_last, calib_slices, n_vc):
    """SVD coil compression matrix from the calibration region.

    ``ksp_cha_last``: k-space with the coil axis LAST; ``calib_slices`` selects
    the (densely sampled) centre used to build the matrix. Returns the
    compressed k-space (same layout) and the (Cha, n_vc) matrix.
    """
    n_cha = ksp_cha_last.shape[-1]
    if n_cha <= n_vc:
        return ksp_cha_last, None
    calib = ksp_cha_last[calib_slices].reshape(-1, n_cha)
    u, _, _ = np.linalg.svd(calib.T @ np.conj(calib), hermitian=False)
    a = u[:, :n_vc]                                       # (Cha, n_vc)
    return np.tensordot(ksp_cha_last, np.conj(a), axes=([-1], [0])), a


def _solve_frame(y, w, sp_device, coil_combine, lamda, iters, calib_width,
                 espirit_crop):
    """Reconstruct one frame: ``(Cha, ...)`` k-space → magnitude image.

    ``coil_combine='sense'`` : ESPIRiT coil maps + a single joint L1-wavelet
    SENSE solve (parallel-imaging unaliasing, needs sensitivity estimation).
    ``coil_combine='rss'``   : map-free — single-coil L1-wavelet CS per coil
    with unit sensitivity, combined by root-sum-of-squares (no ESPIRiT, so no
    sensitivity-map support to leak into air/low-signal regions).

    ``w`` is the sampling-weight (data-consistency) mask broadcastable to the
    spatial dims. ``y`` must already be masked. Returns float32 magnitude, on
    the same intensity scale as the repo's non-unitary numpy IFFT helpers
    so the unitary SigPy FFT does not change the intensity scale.
    """
    import sigpy as sp
    import sigpy.mri as mr
    y, scale = _normalize_for_sigpy(y)
    scale /= float(np.sqrt(np.prod(y.shape[1:])))
    w = w.astype(np.float32)
    if coil_combine == 'sense':
        mps = mr.app.EspiritCalib(y, calib_width=calib_width,
                                  crop=espirit_crop, device=sp_device,
                                  show_pbar=False).run()
        if float(np.abs(sp.to_device(mps, -1)).max()) < 1e-6:
            # eigenvalue crop wiped every voxel (few coils / small calib) —
            # a solve with empty maps silently returns NaN, so retry lower.
            mps = mr.app.EspiritCalib(y, calib_width=calib_width, crop=0.5,
                                      device=sp_device, show_pbar=False).run()
            if float(np.abs(sp.to_device(mps, -1)).max()) < 1e-6:
                raise RuntimeError("ESPIRiT maps are empty even at crop=0.5")
        rec = mr.app.L1WaveletRecon(y, mps, lamda=lamda, weights=w,
                                    max_iter=iters, device=sp_device,
                                    show_pbar=False).run()
        out = np.abs(sp.to_device(rec, -1))
    else:                                                  # per-coil RSS
        acc = None
        ones = np.ones((1,) + y.shape[1:], np.complex64)
        for c in range(y.shape[0]):
            rec = mr.app.L1WaveletRecon(y[c:c + 1], ones, lamda=lamda,
                                        weights=w, max_iter=iters,
                                        device=sp_device,
                                        show_pbar=False).run()
            mag2 = np.abs(sp.to_device(rec, -1)) ** 2
            acc = mag2 if acc is None else acc + mag2
        out = np.sqrt(acc)
    return (out * scale).astype(np.float32)


def _recon_3d_perslice(vol_full, eff_mask, lamda, iters, calib_width,
                       espirit_crop, coil_combine, sp_device, max_slices, log):
    """Original formulation: decouple readout by IFFT, solve 2D per x-slice."""
    n_col, n_lin, n_par, _ = vol_full.shape
    hybrid = ifft_readout(vol_full)                        # (x, Lin, Par, Cha)
    w = eff_mask.astype(np.float32)
    out = np.zeros((n_col, n_lin, n_par), np.float32)
    xs = range(n_col) if max_slices is None else range(min(n_col, max_slices))
    for x in pbar(xs, desc='    CS readout slices', unit='slice'):
        y = hybrid[x].transpose(2, 0, 1) * w[None]         # (Cha, Lin, Par)
        if np.abs(y).max() == 0:
            continue
        out[x] = _solve_frame(y, w, sp_device, coil_combine, lamda, iters,
                              calib_width, espirit_crop)
    return out


def cs_l1wavelet_recon_3d(vol_full, mask, lamda=0.005, iters=60,
                          calib_width=24, espirit_crop=0.95,
                          coil_combine='sense', device_id=0, use_cpu=False,
                          max_slices=None, log=print, backend='auto',
                          calib_vol=None, return_complex=False):
    """Iterative L1-wavelet CS reconstruction of an undersampled 3D volume.

    Parameters
    ----------
    vol_full : ndarray, complex, shape (Col, Lin, Par, Cha)
        Acquired multi-coil k-space with zeros at missing positions.
    mask : ndarray, bool, shape (Lin, Par)
        True at measured phase-encode and partition coordinates.
    lamda, iters, calib_width : float, int, int
        L1-wavelet weight (on unit-peak-normalized data), FISTA iterations,
        ESPIRiT calibration width.
    device_id : int
        GPU id (used when ``use_cpu`` is False).
    use_cpu : bool
        Force CPU sigpy device (-1).
    max_slices : int or None
        Per-slice fallback only: process only the first N readout slices.
    log : callable
        Progress sink (defaults to ``print``).
    calib_vol : ndarray or None
        K-space (same shape as ``vol_full``) whose centre provides the coil
        compression and coil maps instead of ``vol_full``'s own. MP2RAGE
        reconstructs INV1 and INV2 with the maps of INV2 so their complex
        images share one phase reference (needed for the UNI combination).
    return_complex : bool
        Return the complex coil-combined image instead of its magnitude
        (``coil_combine='sense'`` joint solves only).

    Returns
    -------
    out : ndarray, shape (Col, Lin, Par)
        Magnitude image volume (float32), same layout as ``kspace_to_image_3d``
        output; complex64 with ``return_complex``.
    eff_mask : ndarray, bool, shape (Lin, Par)
        The effective sampling mask actually used (measured lines).
    """
    n_col, n_lin, n_par, n_cha = vol_full.shape
    if calib_vol is not None and calib_vol.shape != vol_full.shape:
        raise ValueError(f"calib_vol shape {calib_vol.shape} != data shape "
                         f"{vol_full.shape}")
    eff = np.asarray(mask, dtype=bool)

    # Primary backend: BART pics (the validated recon for the real CS scans).
    if coil_combine == 'sense' and backend in ('auto', 'bart') \
            and bart_available():
        global _BART_GPU_BROKEN
        bart_cpu = use_cpu or _BART_GPU_BROKEN
        log(f"    CS L1-wavelet joint 3D via BART pics -l1 "
            f"(lambda={lamda}, iters={iters}, cw={calib_width}, "
            f"device={'CPU' if bart_cpu else f'GPU{device_id}'})")
        try:
            out = _bart_recon_3d(vol_full, eff, lamda, iters, calib_width,
                                 espirit_crop, device_id, bart_cpu, log,
                                 calib_vol=calib_vol,
                                 return_complex=return_complex)
            return out, eff
        except BartGpuError as e:
            log(f"    BART GPU solve failed ({e})")
        except Exception as e:
            # cc / caldir / file I/O: not a GPU problem, so a CPU retry would
            # only fail the same way (e.g. a full temp disk, see _rm_cfl).
            raise RuntimeError(f"BART {type(e).__name__}: {e} — check free "
                               f"space in the temp dir ({tempfile.gettempdir()})") from e
        if not bart_cpu:
            # Distro bart-cuda builds (Ubuntu 0.7) abort in the GPU FFT path;
            # the CPU solver of the same binary is fine, just slower. Remember
            # the failure so later volumes skip the GPU attempt.
            _BART_GPU_BROKEN = True
            log("    retrying BART pics on CPU (GPU disabled for the rest of "
                "this run; build BART from source with CUDA=1 for GPU CS)")
            try:
                out = _bart_recon_3d(vol_full, eff, lamda, iters, calib_width,
                                     espirit_crop, device_id, True, log,
                                     calib_vol=calib_vol,
                                     return_complex=return_complex)
                return out, eff
            except Exception as e:
                log(f"    BART CPU retry failed ({type(e).__name__}: {e})")
        if not sigpy_available():
            raise RuntimeError("CS recon: BART failed and sigpy is not "
                               "installed (pip install sigpy)")
        log("    using sigpy backend")
    sp_device = _sp_device(device_id, use_cpu)

    # SVD coil compression from the densely-sampled k-space centre.
    cw = min(calib_width, n_lin, n_par)
    cl, cp = n_lin // 2, n_par // 2
    calib_slices = np.s_[:, cl - cw // 2:cl + cw // 2, cp - cw // 2:cp + cw // 2]
    if return_complex and coil_combine != 'sense':
        raise RuntimeError("complex CS output needs coil_combine='sense'")
    vol_cc = vol_full
    cal_cc = vol_full if calib_vol is None else calib_vol
    if coil_combine == 'sense':
        # Compression matrix and maps come from calib_vol when given (see
        # docstring); the same matrix is applied to the data.
        cal_cc, cc_mat = _compress_coils(cal_cc, calib_slices,
                                         _MAX_VIRTUAL_COILS)
        if cc_mat is not None:
            vol_cc = (cal_cc if calib_vol is None else
                      np.tensordot(vol_full, np.conj(cc_mat), axes=([-1], [0])))
            log(f"    coil compression {n_cha} -> {vol_cc.shape[-1]} virtual")

    y = (vol_cc * eff[None, :, :, None]).transpose(3, 0, 1, 2)  # (Cha,C,L,P)
    w = np.broadcast_to(eff[None].astype(np.float32), (n_col, n_lin, n_par))
    mode = (f"ESPIRiT cw={calib_width} crop={espirit_crop}"
            if coil_combine == 'sense' else "per-coil RSS (map-free)")
    log(f"    CS L1-wavelet joint 3D ({mode}, lambda={lamda}, iters={iters}, "
        f"device={'CPU' if use_cpu else f'GPU{device_id}'})")
    try:
        if coil_combine == 'sense':
            # Full-grid 3D EspiritCalib needs a (Cha x Cha x grid) eigen
            # intermediate (~50 GB on an MPRAGE grid), so calibrate per
            # readout slice in hybrid (x, kLin, kPar) space instead — cheap,
            # and the joint 3D FISTA solve below is unchanged.
            mps = _espirit_maps_hybrid(cal_cc, sp_device, calib_width,
                                       espirit_crop, log)
            out = _joint_solve(y, mps, w, sp_device, lamda, iters,
                               return_complex=return_complex)
        else:
            out = _solve_frame(y, w, sp_device, coil_combine, lamda, iters,
                               calib_width, espirit_crop)
    except Exception as e:                    # e.g. GPU OOM on huge grids
        if return_complex:
            raise
        log(f"    joint 3D solve failed ({type(e).__name__}: {e}) — "
            f"falling back to per-readout-slice 2D")
        masked = vol_full * eff[None, :, :, None]
        out = _recon_3d_perslice(masked, eff, lamda, iters, calib_width,
                                 espirit_crop, coil_combine, sp_device,
                                 max_slices, log)
    if return_complex:
        return out.astype(np.complex64), eff
    return out.astype(np.float32), eff


def _espirit_maps_hybrid(vol_cc, sp_device, calib_width, espirit_crop, log):
    """ESPIRiT maps for the whole volume, calibrated per readout slice.

    ``vol_cc``: (Col, Lin, Par, Cha) k-space. Readout is decoupled by a
    centred IFFT; each hybrid slice (Cha, kLin, kPar) gets its own 2D
    EspiritCalib. Returns maps of shape (Cha, Col, Lin, Par).
    """
    import sigpy as sp
    import sigpy.mri as mr
    hybrid = ifft_readout(vol_cc)
    n_col = hybrid.shape[0]
    mps = np.zeros((vol_cc.shape[-1],) + vol_cc.shape[:-1], np.complex64)
    for x in pbar(range(n_col), desc='      ESPIRiT maps', unit='slice'):
        y2 = np.ascontiguousarray(hybrid[x].transpose(2, 0, 1))
        if np.abs(y2).max() == 0:
            continue
        m = mr.app.EspiritCalib(y2, calib_width=calib_width,
                                crop=espirit_crop, device=sp_device,
                                show_pbar=False).run()
        mps[:, x] = sp.to_device(m, -1)
    return mps


def _joint_solve(y, mps, w, sp_device, lamda, iters, return_complex=False):
    """One joint L1-wavelet SENSE solve with precomputed maps."""
    import sigpy as sp
    import sigpy.mri as mr
    y, scale = _normalize_for_sigpy(y)
    scale /= float(np.sqrt(np.prod(y.shape[1:])))
    rec = mr.app.L1WaveletRecon(y, mps, lamda=lamda, weights=w.astype(np.float32),
                                max_iter=iters, device=sp_device,
                                show_pbar=progress_enabled()).run()
    rec = sp.to_device(rec, -1)
    if return_complex:
        return (rec * scale).astype(np.complex64)
    return (np.abs(rec) * scale).astype(np.float32)
