"""Trim readout edges before removing ADC oversampling."""
from __future__ import annotations

import numpy as np

DEFAULT_EDGE_TRIM = 2


def remove_readout_oversampling(raw, axis=0):
    """Remove 2x readout oversampling exactly the way mapVBVD does it
    (``twix_map_obj``: unshifted ifft along the readout, keep the outer
    quarters of the index range, fft back).  Returns complex64; the input is
    not modified."""
    raw = np.moveaxis(np.asarray(raw), axis, 0)
    n = raw.shape[0]
    keep = np.r_[0:n // 4, 3 * n // 4:n]
    flat = raw.reshape(n, -1)
    out = np.empty((keep.size, flat.shape[1]), dtype=np.complex64)
    step = max(1, (1 << 26) // max(n, 1))              # ~1 GB of complex128 per chunk
    for i in range(0, flat.shape[1], step):
        blk = np.fft.ifft(flat[:, i:i + step], axis=0)[keep]
        out[:, i:i + step] = np.fft.fft(blk, axis=0)
    return np.moveaxis(out.reshape((keep.size,) + raw.shape[1:]), 0, axis)


def edge_sample_ratios(raw, axis=0):
    """RMS of the first and last readout sample relative to their inner
    neighbour, over everything else -> (first / second, last / second-to-last).
    Clean data gives ~1 for both (the k-space edge is flat); the contaminated
    MP2RAGE readouts give ~1.2 and ~1.7."""
    raw = np.moveaxis(np.asarray(raw), axis, 0)
    rms = lambda i: float(np.sqrt((np.abs(raw[i]) ** 2).mean()))
    return rms(0) / max(rms(1), 1e-30), rms(-1) / max(rms(-2), 1e-30)


def trim_adc_edges(raw, n_edge, axis=0):
    """Zero the first and last ``n_edge`` samples along ``axis`` in place and
    return the array."""
    if n_edge <= 0:
        return raw
    raw = np.moveaxis(raw, axis, 0)
    if 2 * n_edge >= raw.shape[0]:
        raise ValueError(f"n_edge={n_edge} would zero the whole {raw.shape[0]}-sample readout")
    raw[:n_edge] = 0
    raw[raw.shape[0] - n_edge:] = 0
    return np.moveaxis(raw, 0, axis)


def read_kspace_edge_trimmed(twix_obj, n_edge=DEFAULT_EDGE_TRIM, verbose=True):
    """``twix_obj['']`` with the first/last ``n_edge`` ADC samples of every
    readout zeroed on the raw oversampled data.

    The object's other read flags (``squeeze``, ``flagIgnoreSeg``, ...) are
    honoured, so this is a drop-in replacement for ``twix_obj['']``.  If the
    object has oversampling removal on (mapVBVD's default) it is applied here,
    after the trim, with the identical algorithm; otherwise the oversampled
    readouts are returned trimmed.  ``flagRemoveOS`` is restored afterwards.
    """
    remove_os = bool(twix_obj.flagRemoveOS)
    twix_obj.flagRemoveOS = False
    try:
        raw = twix_obj['']
    finally:
        twix_obj.flagRemoveOS = remove_os
    dims = list(twix_obj.sqzDims) if getattr(twix_obj, 'squeeze', False) else None
    col_axis = dims.index('Col') if dims else 0
    n = raw.shape[col_axis]
    first, last = edge_sample_ratios(raw, col_axis)
    if verbose:
        name = getattr(twix_obj, 'dataType', 'data')
        print(f"  ADC edge trim [{name}]: zeroing the first/last {n_edge} of {n} "
              f"oversampled samples per readout (edge / neighbour RMS before: "
              f"first {first:.2f}x, last {last:.2f}x)", flush=True)
    raw = trim_adc_edges(raw, n_edge, col_axis)
    if remove_os:
        raw = remove_readout_oversampling(raw, col_axis)
    return raw
