"""MosaicMRI (fastMRI-layout + public-schema attrs) HDF5 support.

A small synthetic file mirrors the released elbow files
(``public_schema_version = mosaicmri_2026_fastmri_rectangular_v1``):
``kspace (slices, coils, ro, pe)`` complex64, an ISMRMRD header, a
``reconstruction_rss`` reference and the root attributes.
"""
import subprocess
import sys

import h5py
import numpy as np
import pytest

from mri_recon.h5_io import (
    h5_kspace_format, read_fastmri_meta, detect_pe_undersampling,
    fastmri_canonical_affine, fastmri_axial_affine, load_fastmri_h5,
)


_HDR = """<?xml version='1.0' encoding='utf-8'?>
<ns0:ismrmrdHeader xmlns:ns0="http://www.ismrm.org/ISMRMRD">
  <ns0:measurementInformation><ns0:patientPosition>HFP</ns0:patientPosition>
    <ns0:protocolName /></ns0:measurementInformation>
  <ns0:acquisitionSystemInformation>
    <ns0:systemVendor>SIEMENS</ns0:systemVendor>
    <ns0:systemModel>Avanto_fit</ns0:systemModel>
    <ns0:systemFieldStrength_T>1.49399996</ns0:systemFieldStrength_T>
    <ns0:receiverChannels>4</ns0:receiverChannels>
    <ns0:coilLabel><ns0:coilNumber>22</ns0:coilNumber><ns0:coilName>FlexLarge_4:1:FL4</ns0:coilName></ns0:coilLabel>
    <ns0:coilLabel><ns0:coilNumber>21</ns0:coilNumber><ns0:coilName>FlexLarge_4:1:FL3</ns0:coilName></ns0:coilLabel>
  </ns0:acquisitionSystemInformation>
  <ns0:experimentalConditions><ns0:H1resonanceFrequency_Hz>63675381</ns0:H1resonanceFrequency_Hz></ns0:experimentalConditions>
  <ns0:encoding>
    <ns0:encodedSpace><ns0:matrixSize><ns0:x>{ro}</ns0:x><ns0:y>{pe}</ns0:y><ns0:z>1</ns0:z></ns0:matrixSize>
      <ns0:fieldOfView_mm><ns0:x>320</ns0:x><ns0:y>240.64</ns0:y><ns0:z>5.25</ns0:z></ns0:fieldOfView_mm></ns0:encodedSpace>
    <ns0:reconSpace><ns0:matrixSize><ns0:x>{rx}</ns0:x><ns0:y>{ry}</ns0:y><ns0:z>1</ns0:z></ns0:matrixSize>
      <ns0:fieldOfView_mm><ns0:x>160</ns0:x><ns0:y>160</ns0:y><ns0:z>3.5</ns0:z></ns0:fieldOfView_mm></ns0:reconSpace>
    <ns0:trajectory>cartesian</ns0:trajectory>
    <ns0:parallelImaging><ns0:accelerationFactor>
      <ns0:kspace_encoding_step_1>2</ns0:kspace_encoding_step_1>
      <ns0:kspace_encoding_step_2>1</ns0:kspace_encoding_step_2></ns0:accelerationFactor>
      <ns0:calibrationMode>interleaved</ns0:calibrationMode></ns0:parallelImaging>
  </ns0:encoding>
  <ns0:sequenceParameters><ns0:TR>3510</ns0:TR><ns0:TE>39</ns0:TE><ns0:TI>130</ns0:TI>
    <ns0:flipAngle_deg>150</ns0:flipAngle_deg><ns0:sequence_type>TurboSpinEcho</ns0:sequence_type>
    <ns0:echo_spacing>7.7</ns0:echo_spacing></ns0:sequenceParameters>
  <ns0:userParameters>
    <ns0:userParameterString><ns0:name>tBodyPartExamined</ns0:name><ns0:value>ELBOW</ns0:value></ns0:userParameterString>
  </ns0:userParameters>
</ns0:ismrmrdHeader>"""


def _phantom_kspace(n_sli=3, n_cha=4, ro=64, pe=40, seed=0):
    """Smooth multi-coil phantom -> centred k-space (Sli, Cha, Col, Lin)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:ro, :pe]
    obj = (((yy - ro / 2) / (ro / 3)) ** 2 + ((xx - pe / 2) / (pe / 3)) ** 2 < 1).astype(float)
    obj *= 1 + 0.3 * np.sin(xx / 3.0)
    ks = np.zeros((n_sli, n_cha, ro, pe), np.complex64)
    for s in range(n_sli):
        for c in range(n_cha):
            sens = np.exp(-(((yy - rng.uniform(0, ro)) / ro) ** 2 +
                            ((xx - rng.uniform(0, pe)) / pe) ** 2)) * np.exp(1j * c)
            img = obj * (1 + 0.1 * s) * sens
            ks[s, c] = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img), norm='ortho'))
    return ks


def _rss(ks):
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ks, axes=(-2, -1)),
                                       axes=(-2, -1), norm='ortho'), axes=(-2, -1))
    return np.sqrt((np.abs(img) ** 2).sum(1)).astype(np.float32)


def write_mosaic_h5(path, ks, orientation='SAGITTAL', recon=(32, 32), mask=None):
    n_sli, n_cha, ro, pe = ks.shape
    if mask is not None:
        ks = ks * mask[None, None, None, :]
    rss = _rss(ks)
    c0, l0 = (ro - recon[0]) // 2, (pe - recon[1]) // 2
    rss = rss[:, c0:c0 + recon[0], l0:l0 + recon[1]]
    with h5py.File(path, 'w') as f:
        f.create_dataset('kspace', data=ks.astype(np.complex64))
        f.create_dataset('reconstruction_rss', data=rss)
        f.create_dataset('ismrmrd_header', data=np.bytes_(
            _HDR.format(ro=ro, pe=pe, rx=recon[0], ry=recon[1])))
        f.attrs.update({
            'public_schema_version': 'mosaicmri_2026_fastmri_rectangular_v1',
            'anatomy': 'ELBOW', 'coarse_anatomy': 'UPPER_EXTREMITY',
            'orientation': orientation, 'contrast': 'STIR',
            'acquisition': f'{orientation}_STIR', 'sequence_type': 'TurboSpinEcho',
            'te_ms': 39.0, 'tr_ms': 3510.0, 'ti_ms': 130.0, 'flip_angle_deg': 150.0,
            'system_field_strength_T': 1.49399996, 'system_vendor': 'SIEMENS',
            'system_model': 'Avanto_fit', 'patient_position': 'HFP',
            'num_coils': n_cha, 'num_slices': n_sli, 'receiver_channels': 4.0,
            'calibration_mode': 'interleaved', 'interleaving_dimension': 'average',
            'parallel_imaging_factor_pe': 2.0, 'parallel_imaging_factor_3d': 1.0,
            'effective_sampling_acceleration': np.float32(1.0),
            'rectangular_kspace': True, 'recon_size': np.array([*recon, 1]),
            'encoding_size': np.array([ro, pe, 1]), 'max': float(rss.max()),
            'normalization_applied': False, 'trajectory': 'cartesian',
        })
    return path


@pytest.fixture(scope='module')
def kspace():
    return _phantom_kspace()


@pytest.fixture(scope='module')
def mosaic_file(tmp_path_factory, kspace):
    return write_mosaic_h5(str(tmp_path_factory.mktemp('mosaic') / 'elbow_sag.h5'), kspace)


def test_classified_as_fastmri_layout(mosaic_file):
    assert h5_kspace_format(mosaic_file) == 'fastmri'
    ks, geom = load_fastmri_h5(mosaic_file)
    assert ks.shape == (64, 4, 40, 3)               # (Col, Cha, Lin, Sli)
    assert (geom['recon_col'], geom['recon_lin']) == (32, 32)


def test_meta_merges_header_and_attrs(mosaic_file):
    m = read_fastmri_meta(mosaic_file)
    assert m['is_mosaic'] and m['schema'].startswith('mosaicmri')
    assert m['orientation'] == 'SAGITTAL' and m['anatomy'] == 'ELBOW'
    assert m['contrast'] == 'STIR' and m['sequence_type'] == 'TurboSpinEcho'
    assert (m['tr_ms'], m['te_ms'], m['ti_ms'], m['flip_angle_deg']) == (3510, 39, 130, 150)
    assert m['accel_pe'] == 2 and m['calibration_mode'] == 'interleaved'
    assert m['coil_names'] == ['FlexLarge_4:1:FL4', 'FlexLarge_4:1:FL3']
    assert m['recon_matrix'] == [32, 32, 1] and m['recon_size'] == [32, 32, 1]
    assert m['slice_thickness_mm'] == 3.5 and m['slice_spacing_mm'] == 5.25
    assert m['body_part'] == 'ELBOW' and m['n_slices'] == 3 and m['n_coils'] == 4


def test_canonical_affine_per_orientation():
    shape, sp = (32, 30, 3), (0.5, 0.6, 3.5)
    ax = fastmri_canonical_affine(shape, sp, 'AXIAL')
    assert np.allclose(ax, fastmri_axial_affine(shape, sp))       # unchanged for fastMRI
    assert np.allclose(np.diag(ax)[:3], sp)
    sag = fastmri_canonical_affine(shape, sp, 'SAGITTAL')
    cor = fastmri_canonical_affine(shape, sp, 'CORONAL')
    # slice axis (data axis 2) -> R for sagittal, A for coronal, S for axial
    assert np.flatnonzero(sag[:3, 2])[0] == 0
    assert np.flatnonzero(cor[:3, 2])[0] == 1
    assert np.flatnonzero(ax[:3, 2])[0] == 2
    for a in (ax, sag, cor):                        # pure scaled permutation, centred
        assert np.allclose(np.sort(np.abs(a[:3, :3]).sum(0)), np.sort(sp))
        centre = a @ np.array([*((np.array(shape) - 1) / 2), 1.0])
        assert np.allclose(centre[:3], 0)
    assert np.allclose(fastmri_canonical_affine(shape, sp, None), ax)


def test_undersampling_detection(kspace):
    ks = np.ascontiguousarray(kspace.transpose(2, 1, 3, 0))     # (Col, Cha, Lin, Sli)
    full = detect_pe_undersampling(ks)
    assert full['n_missing'] == 0 and full['factor'] == 1 and full['acs'] == (0, 40)
    n = ks.shape[2]
    for R, off in ((2, 0), (3, 1), (4, 2)):
        m = np.zeros(n, bool)
        m[off::R] = True
        m[n // 2 - 6:n // 2 + 6] = True
        d = detect_pe_undersampling(ks * m[None, None, :, None])
        assert d['factor'] == R, (R, off, d)
        assert d['acs'] is not None and d['acs'][0] <= n // 2 < d['acs'][1]
        assert d['acs'][1] - d['acs'][0] >= 12
        assert d['n_missing'] == int((~m).sum())
    # no ACS block -> acs None, factor still estimated
    m = np.zeros(n, bool)
    m[::2] = True
    d = detect_pe_undersampling(ks * m[None, None, :, None])
    assert d['factor'] == 2 and d['acs'] is None


def _run(*args):
    return subprocess.run([sys.executable, '-m', 'mri_recon', *args],
                          capture_output=True, text=True)


def test_recon_cli_orientation(mosaic_file, tmp_path):
    import nibabel as nib
    out = tmp_path / 'sag.nii.gz'
    r = _run('-i', mosaic_file, '-o', str(out), '--cpu')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'MosaicMRI' in r.stdout and 'canonical sagittal' in r.stdout
    img = nib.load(str(out))
    assert img.shape == (32, 32, 3)
    assert nib.aff2axcodes(img.affine) == ('S', 'A', 'R')
    # the in-plane image matches the file's reconstruction_rss up to rot/flip
    with h5py.File(mosaic_file) as f:
        ref = np.transpose(f['reconstruction_rss'][:], (1, 2, 0))
    ref = np.flip(np.rot90(ref, 1, axes=(0, 1)), axis=2)
    a = np.asanyarray(img.dataobj).astype(float)
    assert np.corrcoef(a.ravel(), ref.ravel())[0, 1] > 0.999


def test_recon_cli_accelerated_file_grappa(kspace, tmp_path):
    import nibabel as nib
    n = kspace.shape[-1]
    m = np.zeros(n, bool)
    m[n // 2 % 2::2] = True
    m[n // 2 - 8:n // 2 + 8] = True
    acc = write_mosaic_h5(str(tmp_path / 'acc.h5'), kspace, 'AXIAL', mask=m)
    full = write_mosaic_h5(str(tmp_path / 'full.h5'), kspace, 'AXIAL')
    for name, extra in (('full', ()), ('grappa', ()), ('zf', ('--no-grappa',))):
        src = full if name == 'full' else acc
        r = _run('-i', src, '-o', str(tmp_path / f'{name}.nii.gz'), '--cpu', *extra)
        assert r.returncode == 0, r.stdout + r.stderr
        if name == 'grappa':
            assert 'undersampled' in r.stdout and 'GRAPPA R=2' in r.stdout
        if name == 'zf':
            assert '--no-grappa' in r.stdout
    ref = nib.load(str(tmp_path / 'full.nii.gz')).get_fdata()
    err = {k: np.linalg.norm(nib.load(str(tmp_path / f'{k}.nii.gz')).get_fdata() - ref)
           / np.linalg.norm(ref) for k in ('grappa', 'zf')}
    assert err['grappa'] < err['zf'], err
    assert err['grappa'] < 0.1, err


def test_recon_cli_splits_interleaved_sets(tmp_path):
    """source_set_count = 2 (Dixon): slices alternate between two sets at the
    same position; recon writes one volume per set instead of the interleave."""
    import nibabel as nib
    ks = _phantom_kspace(n_sli=3)
    inter = np.empty((6,) + ks.shape[1:], ks.dtype)
    inter[0::2] = ks                   # set 1 at full brightness
    inter[1::2] = 0.5 * ks             # set 2: same positions, half intensity
    path = write_mosaic_h5(str(tmp_path / 'dixon.h5'), inter, 'CORONAL')
    with h5py.File(path, 'a') as f:
        f.attrs['source_set_count'] = 2
        f.attrs['num_slices'] = 6
    assert read_fastmri_meta(path)['n_sets'] == 2
    r = _run('-i', path, '-o', str(tmp_path / 'dx.nii.gz'), '--cpu')
    assert r.returncode == 0, r.stdout + r.stderr
    assert '2 acquisition sets interleaved' in r.stdout
    assert not (tmp_path / 'dx.nii.gz').exists()
    s1 = nib.load(str(tmp_path / 'dx_set1.nii.gz'))
    s2 = nib.load(str(tmp_path / 'dx_set2.nii.gz'))
    assert s1.shape == (32, 32, 3) and s2.shape == (32, 32, 3)
    a1, a2 = (np.asanyarray(v.dataobj).astype(float) for v in (s1, s2))
    # both sets hold the same anatomy (NIfTI is 8-bit normalised per volume)
    assert np.corrcoef(a1.ravel(), a2.ravel())[0, 1] > 0.99
    # and the slice order within a set is the acquisition order
    assert nib.aff2axcodes(s1.affine) == ('R', 'S', 'A')


def test_calgary_campinas(tmp_path):
    import nibabel as nib
    from mri_recon.reconstruct import reconstruct

    path = tmp_path / "volume.h5"
    output = tmp_path / "volume.nii.gz"
    rng = np.random.default_rng(5)
    with h5py.File(path, "w") as f:
        f["kspace"] = rng.standard_normal((16, 12, 8, 4)).astype(np.float32)
    assert h5_kspace_format(path) == "cc359"
    reconstruct(path, output, use_cpu=True)
    img = nib.load(output)
    assert sorted(img.shape) == [8, 12, 16]
    assert nib.aff2axcodes(img.affine) == ("R", "A", "S")
    assert np.isfinite(img.get_fdata()).all() and img.get_fdata().max() > 0


def test_reject_non_kspace_h5(tmp_path):
    from mri_recon.reconstruct import reconstruct

    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as f:
        f["image"] = np.zeros((8, 8))
    with pytest.raises(ValueError, match="kspace"):
        reconstruct(path, tmp_path / "out.nii.gz", use_cpu=True)
