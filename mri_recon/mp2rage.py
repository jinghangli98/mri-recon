"""MP2RAGE UNI and background-denoised ("robust") UNI from complex coil images.

The UNI image is ``Re(INV1* INV2) / (|INV1|^2 + |INV2|^2)``.  In air the
denominator is noise only, so the ratio is a random number in [-0.5, 0.5]
and the background looks like salt-and-pepper.  O'Brien et al. (2014,
PLoS ONE 9:e99676) regularise it with a noise term ``beta``::

    UNI_den = (Re(INV1* INV2) - beta) / (|INV1|^2 + |INV2|^2 + 2 beta)

which pushes noise-only voxels to -0.5 (black) and leaves tissue, where the
signal dominates beta, essentially untouched.  ``beta = (factor x sigma)^2``
with ``sigma`` the background level of |INV2|.

This is the same combination as the ``dm`` tool (nexus-imaging
``denoise_mp2rage``, a port of J. P. Marques' ``RobustCombination``), but
computed here from the complex per-coil images inside the reconstruction, so
the sign of INV1 is exact instead of recovered from the magnitude images, and
the coil sum is done once, coherently, for numerator and denominator.

The regularisation factor follows ``dm``: with ``'auto'`` the background
standard deviation of UNI_den is evaluated for factors 1..15 and the knee is
taken (first factor whose extra noise reduction falls below 5 % of the
largest step).  The factor is dimensionless, so the same value means the same
thing here and in ``dm``.
"""
from __future__ import annotations

import numpy as np

UNI_SCALE = 4095.0
AUTO_FACTORS = tuple(range(1, 16))


def uni_terms(img1, img2):
    """Coil-summed numerator ``sum_c Re(conj(i1) i2)`` and denominator
    ``sum_c |i1|^2 + |i2|^2`` of (..., Cha) complex arrays."""
    num = np.sum(np.real(np.conj(img1) * img2), axis=-1)
    den = np.sum(np.abs(img1) ** 2 + np.abs(img2) ** 2, axis=-1)
    return num, den


def uni_from_terms(num, den, beta=0.0):
    """UNI in [-0.5, 0.5]; ``beta`` > 0 gives the robust combination."""
    return (num - beta) / (den + 2.0 * beta + 1e-30)


def to_uni_scale(uni, integer=False):
    """[-0.5, 0.5] -> [0, 4095] (Siemens UNI convention): float32, or rounded
    int16 with ``integer=True`` (as ``dm`` writes it)."""
    scaled = np.clip((uni + 0.5) * UNI_SCALE, 0, UNI_SCALE)
    if integer:
        return np.round(scaled).astype(np.int16)
    return scaled.astype(np.float32)


def _corner_mask(shape, frac=0.1):
    """Mask of the four corner blocks in the first two axes (all of axis 2+):
    the background used for the noise level (matches ``dm``, which takes the
    image corners)."""
    n0, n1 = shape[0], shape[1]
    a, b = max(int(n0 * frac), 1), max(int(n1 * frac), 1)
    m = np.zeros(shape[:2], bool)
    m[:a, :b] = m[:a, -b:] = m[-a:, :b] = m[-a:, -b:] = True
    return m


def background_level(inv2_mag, frac=0.1):
    """Mean |INV2| in the corner blocks (``sigma`` of the noise term).  Falls
    back to the 1st percentile of the non-zero magnitude if the corners are
    empty (e.g. zero-filled)."""
    m = _corner_mask(inv2_mag.shape, frac)
    bg = float(np.mean(inv2_mag[m]))
    if not np.isfinite(bg) or bg <= 0:
        nz = inv2_mag[inv2_mag > 0]
        bg = float(np.percentile(nz, 1)) if nz.size else 1.0
    return bg


def auto_regularization(num, den, sigma, factors=AUTO_FACTORS, frac=0.1, knee=0.05):
    """Knee of background-std vs factor (``dm``'s ``detect_optimal_regularization``).

    For each factor the std of the denoised UNI over the corner blocks is
    computed; the first factor whose noise reduction over the previous one is
    below ``knee`` x the largest reduction is returned."""
    m = _corner_mask(num.shape, frac)
    nb, db = num[m], den[m]
    stds = np.array([np.std(uni_from_terms(nb, db, (f * sigma) ** 2)) for f in factors])
    red = -np.diff(stds)
    if red.size == 0:
        return float(factors[0])
    thr = knee * red.max()
    for i, r in enumerate(red):
        if r < thr:
            return float(factors[i])
    return float(factors[-1])


def robust_uni(img1, img2, regularization='auto', beta=None):
    """Background-denoised UNI from (..., Cha) complex INV1 / INV2 images.

    Returns ``(uni_den, factor, beta)`` with ``uni_den`` rounded to integers
    on the [0, 4095] scale (int16); ``beta`` is the regularization term
    actually used, ``(factor * sigma)**2`` with ``sigma`` the background
    level of |INV2|.
    ``regularization``: ``'auto'`` (knee search, as ``dm``) or a number (the
    noise multiplier, e.g. 8).
    ``beta``: use this regularization term directly instead of estimating
    ``sigma`` from these images (``factor`` is then returned as None)."""
    num, den = uni_terms(img1, img2)
    if beta is not None:
        return to_uni_scale(uni_from_terms(num, den, float(beta)), integer=True), None, float(beta)
    sigma = background_level(np.sqrt(np.sum(np.abs(img2) ** 2, axis=-1)))
    if isinstance(regularization, str):
        if regularization.lower() != 'auto':
            raise ValueError(f"regularization must be 'auto' or a number, got {regularization!r}")
        factor = auto_regularization(num, den, sigma)
    else:
        factor = float(regularization)
    beta = (factor * sigma) ** 2
    return to_uni_scale(uni_from_terms(num, den, beta), integer=True), factor, beta
