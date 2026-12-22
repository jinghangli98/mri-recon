"""fastMRI-prostate diffusion (AXDIFF) reconstruction.

Faithful NumPy port of the official NYU pipeline
(github.com/cai2r/fastMRI_prostate, ``reconstruction/dwi``):

1. trapezoidal regridding of the ramp-sampled EPI readout (grid matrix from
   the ISMRMRD ``trajectoryDescription`` timing parameters);
2. GRAPPA (kernel 5x5 in the (phase, readout) plane, Tikhonov lamda=0.01)
   with weights computed per slice from the fully-sampled 32-line
   ``calibration_data``, applied to every average (R=2: odd PE lines
   acquired, even lines filled);
3. centred IFFT (phase + readout) and coil combination with the file's
   ``coil_sens_maps`` (sum of image * conj(sens) over coils);
4. magnitude averaging into the six diffusion-weighted images using the
   dataset's fixed 50-average layout (4 averages per b50 direction, 12 per
   b1000 direction; averages 0-1 are discarded by the official mapping);
5. trace (geometric mean over directions), per-slice log-linear ADC fit,
   and the extrapolated b1500 image.

The math matches the reference implementation; only the per-hole GRAPPA
application loop is vectorised (batched over holes and averages per kernel
geometry), which changes nothing but floating-point summation order.

The files' ``phase_correction`` navigators are not used by the official
pipeline (EPI phase correction was applied upstream of the released
k-space); they are ignored here as well.
"""
import numpy as np

try:
    from skimage.util import view_as_windows
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "scikit-image is required for the fastMRI-prostate DWI pipeline "
        "(pip install scikit-image)."
    ) from e


# Official 50-average layout: index ranges per b-value/direction
# (fastmri_prostate.reconstruction.dwi.prostate_dwi_recon.compute_averages).
_B50_SLICES = {'x': slice(2, 21, 6), 'y': slice(3, 22, 6), 'z': slice(4, 23, 6)}
_B1000_SLICES = {
    'x': (slice(5, 24, 6), slice(26, 48, 3)),
    'y': (slice(6, 25, 6), slice(27, 49, 3)),
    'z': (slice(7, 26, 6), slice(28, 50, 3)),
}


# ---------------------------------------------------------------------------
# Trapezoidal regridding (ramp-sampled EPI readout)
# ---------------------------------------------------------------------------

def get_grid_mat(epi_params):
    """Sinc/density regridding matrix for the trapezoidal EPI readout.

    epi_params needs ``rampUpTime``, ``rampDownTime``, ``flatTopTime``,
    ``acqDelayTime`` (us) and optionally ``numSamples``/``dwellTime`` (the
    reference hardcodes 200 samples / 580 us ADC duration, which is exactly
    numSamples * dwellTime for the released prostate DWI data).
    """
    t_rampup = epi_params['rampUpTime']
    t_rampdown = epi_params['rampDownTime']
    t_flattop = epi_params['flatTopTime']
    t_delay = epi_params['acqDelayTime']

    adc_nos = int(epi_params.get('numSamples', 200))
    t_adcdur = float(epi_params.get('dwellTime', 2.9)) * adc_nos

    if t_rampup == 0:
        return np.eye(adc_nos, dtype=np.float32)

    tt = np.linspace(t_delay, t_delay + t_adcdur, adc_nos)
    kk = np.zeros(adc_nos)
    for zz in range(adc_nos):
        if tt[zz] < t_rampup:
            kk[zz] = (0.5 / t_rampup) * tt[zz] ** 2
        elif tt[zz] > (t_rampup + t_flattop):
            kk[zz] = (0.5 / t_rampup) * t_rampup ** 2 + (tt[zz] - t_rampup) \
                - (0.5 / t_rampdown) * (tt[zz] - t_rampup - t_flattop) ** 2
        else:
            kk[zz] = (0.5 / t_rampup) * t_rampup ** 2 + (tt[zz] - t_rampup)

    kk = kk - kk[adc_nos // 2 - 1]
    need_kk = np.linspace(kk[0], kk[-1], adc_nos)
    delta_k = need_kk[1] - need_kk[0]

    density = np.diff(kk)
    density = np.append(density, density[0])

    grid_mat = np.sinc(
        (np.tile(need_kk, (adc_nos, 1)).T - np.tile(kk, (adc_nos, 1))) / delta_k
    )
    grid_mat = np.tile(density, (adc_nos, 1)) * grid_mat
    grid_mat = grid_mat / (1e-12 + np.tile(np.sum(grid_mat, axis=1),
                                           (adc_nos, 1)).T)
    return grid_mat.astype(np.float32)


def trapezoidal_regridding(ksp, grid_mat):
    """Regrid the readout axis (second-to-last) of ``(..., coils, ro, pe)``."""
    return np.einsum('ij,...jp->...ip', grid_mat, ksp).astype(np.complex64)


# ---------------------------------------------------------------------------
# GRAPPA (port of fastmri_prostate.reconstruction.grappa.Grappa)
# ---------------------------------------------------------------------------

class ProstateGrappa:
    """GRAPPA on a (phase, readout, coils) grid, reference-faithful.

    Kernel geometries (unique sampling patterns around each k-space hole) are
    extracted once from a template slice; weights are solved per slice from
    the calibration data with Tikhonov regularisation; application is the
    reference per-hole source/weight product, batched over holes and a
    leading averages axis.
    """

    def __init__(self, ksp_template, kernel_size=(5, 5), lamda=0.01):
        self.kernel_size = kernel_size
        self.lamda = lamda
        self._geometries(ksp_template)

    def _geometries(self, ksp):
        kx, ky = self.kernel_size
        kx2, ky2 = kx // 2, ky // 2
        nc = ksp.shape[-1]

        mask = np.pad(np.abs(ksp[..., 0]) > 0, ((kx2, kx2), (ky2, ky2)))
        P = view_as_windows(mask, (kx, ky))
        Psh = P.shape[:2]
        P = P.reshape((-1, kx, ky))
        P, iidx = np.unique(P, return_inverse=True, axis=0)

        validP = np.argwhere(~P[:, kx2, ky2]).squeeze()
        invalidP = np.argwhere(np.all(P == 0, axis=(1, 2)))
        validP = np.atleast_1d(np.setdiff1d(validP, invalidP,
                                            assume_unique=True))

        # Per-coil source masks (the reference tiles the 2D pattern over coils).
        self.patches = np.tile(P[..., None], (1, 1, 1, nc))
        self.patch_indices = validP
        self.holes = {}
        for ii in validP:
            idx = np.unravel_index(np.argwhere(iidx == ii), Psh)
            x = np.atleast_1d((idx[0] + kx2).squeeze())
            y = np.atleast_1d((idx[1] + ky2).squeeze())
            self.holes[ii] = (x, y)

    def compute_weights(self, calib):
        """Weights from a (phase, readout, coils) calibration block."""
        kx, ky = self.kernel_size
        kx2, ky2 = kx // 2, ky // 2
        nc = calib.shape[-1]

        calib = np.pad(calib, ((kx2, kx2), (ky2, ky2), (0, 0)))
        A = view_as_windows(calib, (kx, ky, nc)).reshape((-1, kx, ky, nc))

        weights = {}
        for ii in self.patch_indices:
            S = A[:, self.patches[ii]]
            T = A[:, kx2, ky2, :]
            ShS = S.conj().T @ S
            ShT = S.conj().T @ T
            lamda0 = self.lamda * np.linalg.norm(ShS) / ShS.shape[0]
            weights[ii] = np.linalg.solve(
                ShS + lamda0 * np.eye(ShS.shape[0]), ShT).T
        return weights

    def apply_weights(self, ksp, weights):
        """Fill the holes of ``(..., phase, readout, coils)`` k-space.

        Leading axes (e.g. averages) are batched; sampled entries pass
        through unchanged, exactly like the reference ``recon + kspace``.
        """
        kx, ky = self.kernel_size
        kx2, ky2 = kx // 2, ky // 2

        pad = [(0, 0)] * (ksp.ndim - 3) + [(kx2, kx2), (ky2, ky2), (0, 0)]
        padded = np.pad(ksp, pad)
        out = padded.copy()
        for ii in self.patch_indices:
            x, y = self.holes[ii]
            dx, dy, dc = np.nonzero(self.patches[ii])
            # Absolute source coordinates for every hole: window top-left is
            # (x - kx2, y - ky2), offset by the in-kernel source positions.
            src = padded[..., x[:, None] + (dx[None, :] - kx2),
                         y[:, None] + (dy[None, :] - ky2), dc[None, :]]
            out[..., x, y, :] = src @ weights[ii].T
        return out[..., kx2:-kx2, ky2:-ky2, :]


# ---------------------------------------------------------------------------
# IFFT, averaging, diffusion metrics (reference-faithful)
# ---------------------------------------------------------------------------

def ifftnd(kspace, axes):
    """Centred IFFT with sqrt(N) scaling (reference ``utils.ifftnd``)."""
    img = np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(kspace, axes=axes), axes=axes),
        axes=axes)
    img *= np.sqrt(np.prod(np.take(img.shape, axes)))
    return img


def compute_averages(img_vol):
    """(50, Sli, ro, pe) magnitudes → dict of six direction images."""
    out = {}
    for ax, sl in _B50_SLICES.items():
        out[f'b50{ax}'] = np.sum(img_vol[sl], axis=0) / 4
    for ax, (sl1, sl2) in _B1000_SLICES.items():
        out[f'b1000{ax}'] = (np.sum(img_vol[sl1], axis=0)
                             + np.sum(img_vol[sl2], axis=0)) / 12
    return out


def _adc_slice(raw_images, adc_scale, b_values):
    """Per-slice log-linear ADC fit (reference ``diffusion_metrics.adc``).

    raw_images: (ro, pe, 3 directions, 2 b-values).
    """
    if np.mean(raw_images) < 1e-3:
        raw_images = 1e5 * raw_images

    log_image = np.log(raw_images + 1.0)
    sum_log_image = np.mean(log_image, axis=2)

    X = np.column_stack((b_values, np.ones(2)))
    Y = sum_log_image.reshape(-1, len(b_values)).T
    res = np.linalg.lstsq(X, Y, rcond=None)[0]

    tmp = res[0, :].reshape(sum_log_image.shape[:2])
    b0_img = np.exp(res[1, :].reshape(sum_log_image.shape[:2]))
    b0_img[np.isnan(b0_img)] = 0

    adc_map = tmp * adc_scale
    adc_map[(adc_map < 0) | np.isnan(adc_map)] = 0
    return adc_map, b0_img


def _b1500(adc_map, b0_img, adc_scale, b_values):
    """Extrapolated b1500 image (reference ``diffusion_metrics.b1500``)."""
    noise_level = 12
    noise_threshold_max_adc = 300
    calculated_b_value = 1500
    noise_threshold_min_b0 = noise_level

    minimal_pixel_fraction = 0.01
    b0_intensity = b0_img[(adc_map < noise_threshold_max_adc)
                          & (b0_img > noise_threshold_min_b0)]
    if len(b0_intensity) > ((minimal_pixel_fraction * adc_map.size) + 1):
        noise_level = np.percentile(b0_intensity, 50) * 3

    noise_estimation_adc_offset = 1000
    adc_offset = np.where(
        (noise_level > 0) & (b0_img < noise_level),
        noise_estimation_adc_offset
        * np.sqrt(np.maximum(1 - (b0_img / noise_level) ** 2, 0)),
        0)

    neg_calc_b_value = calculated_b_value / adc_scale
    neg_max_b_value = b_values[-1] / adc_scale
    tmp_exponent = (neg_calc_b_value - neg_max_b_value) \
        * np.maximum(adc_map, adc_offset) + neg_max_b_value * adc_map
    return b0_img * np.exp(tmp_exponent)


def compute_trace_adc_b1500(img_dict):
    """Add trace_b50/trace_b1000/adc_map/b1500 to the direction images."""
    img_dict['trace_b50'] = np.cbrt(img_dict['b50x'] * img_dict['b50y']
                                    * img_dict['b50z'])
    img_dict['trace_b1000'] = np.cbrt(img_dict['b1000x'] * img_dict['b1000y']
                                      * img_dict['b1000z'])

    adc_scale = -1e+6
    b_values = [50, 1000]
    recon_shape = img_dict['b50x'].shape

    adc_vol = np.zeros(recon_shape + (3, 2))
    for i, b in enumerate(b_values):
        for j, ax in enumerate('xyz'):
            adc_vol[..., j, i] = img_dict[f'b{b}{ax}']

    adc_map, b0_img = map(np.array, zip(
        *[_adc_slice(adc_vol[sl], adc_scale, b_values)
          for sl in range(recon_shape[0])]))
    img_dict['adc_map'] = adc_map
    img_dict['b1500'] = _b1500(adc_map, b0_img, adc_scale, b_values)
    return img_dict


def flip_and_crop(vol, crop_to_size):
    """Reference ``center_crop_im(flip_im(vol, 0), size)``: per-slice flipud
    of (Sli, ro, pe), then centre-crop the trailing two axes."""
    vol = vol[:, ::-1, :]
    x_crop = int(vol.shape[-1] / 2 - crop_to_size[0] / 2)
    y_crop = int(vol.shape[-2] / 2 - crop_to_size[1] / 2)
    return vol[:, y_crop:y_crop + crop_to_size[1],
               x_crop:x_crop + crop_to_size[0]]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def dwi_reconstruction(kspace, calibration, coil_sens_maps, epi_params,
                       crop_size=(100, 100), log=print):
    """Official fastMRI-prostate DWI recon.

    kspace:         (averages, slices, coils, ro, pe) complex, R=2 in pe.
    calibration:    (slices, coils, ro, pe_acs) fully-sampled ACS.
    coil_sens_maps: (slices, coils, ro, pe).
    epi_params:     trajectoryDescription timing dict for the regridding.

    Returns the dict of (slices, *crop_size) maps: b50x/y/z, b1000x/y/z,
    trace_b50, trace_b1000, adc_map, b1500.
    """
    n_avg, n_sli, n_cha, n_ro, n_pe = kspace.shape
    grid_mat = get_grid_mat(epi_params)

    # Kernel geometry from the first regridded slice (sampling pattern is
    # identical across averages and slices).
    template = trapezoidal_regridding(kspace[0, 0], grid_mat)  # (cha, ro, pe)
    grappa = ProstateGrappa(template.transpose(2, 1, 0))       # (pe, ro, cha)

    log(f"  GRAPPA weights from calibration ({n_sli} slices)...")
    weights = {}
    for sl in range(n_sli):
        cal = trapezoidal_regridding(calibration[sl], grid_mat)
        weights[sl] = grappa.compute_weights(cal.transpose(2, 1, 0))

    img_vol = np.zeros((n_avg, n_sli, n_ro, n_pe), dtype=np.complex128)
    for sl in range(n_sli):
        if sl % 5 == 0:
            log(f"  GRAPPA + coil combine: slice {sl}/{n_sli}")
        reg = trapezoidal_regridding(kspace[:, sl], grid_mat)  # (avg,cha,ro,pe)
        filled = grappa.apply_weights(reg.transpose(0, 3, 2, 1), weights[sl])
        img = ifftnd(filled, axes=(1, 2))                      # (avg,pe,ro,cha)
        img = img.transpose(0, 3, 2, 1)                        # (avg,cha,ro,pe)
        img_vol[:, sl] = np.sum(img * coil_sens_maps[sl].conj(), axis=1)

    img_dict = compute_averages(np.abs(img_vol))
    img_dict = compute_trace_adc_b1500(img_dict)
    return {k: flip_and_crop(v, crop_size) for k, v in img_dict.items()}
