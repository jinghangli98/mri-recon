"""fastMRI-prostate T2-weighted (AXT2) reconstruction.

Faithful NumPy port of the official NYU pipeline
(github.com/cai2r/fastMRI_prostate, ``reconstruction/t2``).

Unlike the diffusion product this is a Cartesian TSE acquisition (no EPI
ramp regridding).  The k-space is ``(3 averages, slices, coils, ro, pe)``
acquired at R=2 with the phase-encode sampling *interleaved across
averages*: averages 0 and 2 take the odd PE lines, average 1 takes the even
lines, so the three averages together fully sample k-space.  The official
recon therefore:

1. builds two GRAPPA kernels — one per sampling pattern (avg 0/2 share one,
   avg 1 the other) — with weights solved per slice from the fully-sampled
   ``calibration_data``;
2. GRAPPA-fills each average's holes, zero-pads the phase-encode axis to the
   encoded readout width (so DC stays centred), centred-IFFTs and RSS coil-
   combines each average (per-slice ``flipud``);
3. averages the three magnitude images and centre-crops to 320x320.

The GRAPPA itself reuses :class:`mri_recon.prostate_dwi.ProstateGrappa`,
validated bit-exact against the reference ``Grappa`` class.
"""
import numpy as np

from .prostate_dwi import ProstateGrappa, ifftnd


def zero_pad_pe(ksp, padding):
    """Zero-pad the phase-encode (last) axis by ``padding`` total lines.

    ``padding`` = (encoded readout width - acquired PE lines) / 2; split
    floor/ceil when fractional, matching the reference ``zero_pad_kspace_hdr``
    (DC stays centred so the subsequent centred IFFT is correct).
    """
    if padding % 2 != 0:
        left, right = int(np.floor(padding)), int(np.ceil(padding))
    else:
        left = right = int(padding)
    pad = [(0, 0)] * (ksp.ndim - 1) + [(left, right)]
    return np.pad(ksp, pad)


def center_crop(vol, size):
    """Centre-crop the trailing two axes of ``(slices, x, y)`` to ``size``
    (reference ``center_crop_im``)."""
    x0 = int(vol.shape[-1] / 2 - size[0] / 2)
    y0 = int(vol.shape[-2] / 2 - size[1] / 2)
    return vol[:, y0:y0 + size[1], x0:x0 + size[0]]


def _coil_combine(ksp_sli_cha_ro_pe):
    """(slices, coils, ro, pe) k-space → (slices, ro, pe) RSS magnitude.

    Per slice: centred IFFT over (ro, pe), root-sum-of-squares over coils,
    then ``flipud`` (reference ``create_coil_combined_im``)."""
    n_sli, _, n_ro, n_pe = ksp_sli_cha_ro_pe.shape
    out = np.zeros((n_sli, n_ro, n_pe))
    for i in range(n_sli):
        img = ifftnd(ksp_sli_cha_ro_pe[i], axes=(1, 2))   # (coils, ro, pe)
        rss = np.sqrt(np.sum(np.abs(img) ** 2, axis=0))
        out[i] = np.flipud(rss)
    return out


def t2_grappa_fill(kspace, calibration, log=print):
    """GRAPPA-fill every average's R=2 holes on the *acquired* PE grid.

    kspace:      (averages, slices, coils, ro, pe) complex, R=2 interleaved
                 across averages (avg 0/2 odd lines, avg 1 even lines).
    calibration: (slices, coils, ro, pe_acs) fully-sampled ACS.

    Returns the GRAPPA-filled array before phase-encode padding.
    """
    n_avg, n_sli, n_cha, n_ro, n_pe = kspace.shape

    # One kernel geometry per sampling pattern: avg 0/2 (odd lines), avg 1
    # (even lines).  Templates from slice 0 of each pattern.
    log("  Building GRAPPA kernels (2 sampling patterns)...")
    g0 = ProstateGrappa(kspace[0, 0].transpose(2, 1, 0))   # (pe, ro, cha)
    g1 = ProstateGrappa(kspace[1, 0].transpose(2, 1, 0))

    log(f"  GRAPPA weights from calibration ({n_sli} slices x 2)...")
    w0, w1 = {}, {}
    for sl in range(n_sli):
        cal = calibration[sl].transpose(2, 1, 0)           # (pe_acs, ro, cha)
        w0[sl] = g0.compute_weights(cal)
        w1[sl] = g1.compute_weights(cal)

    # avg index -> (grappa object, weight dict) per the reference mapping.
    plan = [(g0, w0), (g1, w1), (g0, w0)][:n_avg]

    filled = np.zeros((n_avg, n_sli, n_cha, n_ro, n_pe), dtype=np.complex64)
    for avg, (g, w) in enumerate(plan):
        log(f"  GRAPPA fill: average {avg}/{n_avg}")
        for sl in range(n_sli):
            f = g.apply_weights(kspace[avg, sl].transpose(2, 1, 0), w[sl])
            filled[avg, sl] = f.transpose(2, 1, 0)         # (cha, ro, pe)
    return filled


def coil_combine_mean(filled, padding, crop_size=(320, 320)):
    """Official combine: zero-pad PE, RSS each average, mean magnitudes, crop.

    filled: ``(averages, slices, coils, ro, pe)`` (unpadded, from
    :func:`t2_grappa_fill`).  Returns ``(slices, *crop_size)``.
    """
    im = np.mean([_coil_combine(zero_pad_pe(filled[a], padding))
                  for a in range(filled.shape[0])], axis=0)
    return center_crop(im, crop_size)


def t2_reconstruction(kspace, calibration, padding, crop_size=(320, 320),
                      log=print):
    """Official fastMRI-prostate T2 recon.

    Returns the RSS magnitude volume ``(slices, *crop_size)``.
    """
    filled = t2_grappa_fill(kspace, calibration, log=log)
    return coil_combine_mean(filled, padding, crop_size)
