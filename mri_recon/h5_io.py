"""Raw k-space HDF5 loaders for Calgary-Campinas (CC359), fastMRI and MosaicMRI.

MosaicMRI (https://github.com/AIF4S/mosaicmri, schema
``mosaicmri_2026_fastmri_rectangular_v1``) files are fastMRI-layout files --
``kspace`` ``(slices, coils, readout, phase)`` complex64, an ``ismrmrd_header``
and a ``reconstruction_rss`` reference -- with a rich set of root attributes
(anatomy, orientation, contrast, sequence type, TE/TR/TI, acquired PAT factor,
``recon_size`` ...).  They load through the fastMRI path; the attributes are
exposed by :func:`read_fastmri_meta` and the orientation attribute selects the
canonical affine (:func:`fastmri_canonical_affine`).  Accelerated MosaicMRI
files (challenge sets, zero phase-encode lines) are detected by
:func:`detect_pe_undersampling`.

:func:`h5_kspace_format` classifies a ``.h5`` as ``'cc359'`` or ``'fastmri'``;
:func:`load_cc_h5` and :func:`load_fastmri_h5` load each into the recon
pipeline's k-space layout, with matching affine helpers
(:func:`cc_canonical_affine`, :func:`fastmri_axial_affine`).

CC359 Raw-data files (e.g. ``Multi-channel/12-channel/Train/*.h5``) hold a
single ``kspace`` dataset of shape ``(nx, ny, nz, 2*ncoils)`` float32:

* the readout (first axis) has already been inverse-FFT'd by the dataset
  authors (hybrid x-ky-kz space);
* the last axis interleaves real/imag per coil (``[..., ::2] + 1j*[..., 1::2]``);
* the ky-kz planes are DC-centred but follow a convention WITHOUT the final
  image-domain fftshift: ``ifft2(ifftshift(k))`` yields the centred image
  (the pipeline's ``fftshift(ifft2(ifftshift(k)))`` quarters the brain, and
  skipping the pre-ifftshift leaves a half-FOV linear phase ramp that lands
  k-space DC in the corner after any forward shifted FFT).

``load_cc_h5`` rebuilds complex coil data, takes the ramp-free centred image
per the CC convention, forward-FFTs it into the pipeline's centred k-space
convention on all three axes (so ``utils.kspace_to_image_3d`` round-trips
exactly and DC sits at ``n//2`` on every axis), and reorders the axes to the
recon pipeline's ``(Col, Lin, Cha, Par)`` layout.
"""
import numpy as np
import h5py


_ISMRMRD_NS = {'i': 'http://www.ismrm.org/ISMRMRD'}


def h5_kspace_format(path):
    """Identify the acquisition layout from k-space shape, dtype and calibration."""
    with h5py.File(path, 'r') as f:
        if 'kspace' not in f or not isinstance(f['kspace'], h5py.Dataset):
            raise ValueError("Expected a 'kspace' dataset in the HDF5 file.")
        ks = f['kspace']
        if np.iscomplexobj(ks):
            if ks.ndim == 5 and 'calibration_data' in f:
                return 'fastmri_prostate_dwi' if 'coil_sens_maps' in f else 'fastmri_prostate_t2'
            if ks.ndim == 4:
                return 'fastmri'
        elif ks.ndim == 4 and ks.shape[-1] % 2 == 0 and ks.dtype.kind == 'f':
            return 'cc359'
        raise ValueError(f"Unsupported HDF5 k-space layout: {ks.shape}, {ks.dtype}.")


def load_cc_h5(path):
    """Load a CC359 multi-channel raw .h5 file as (Col, Lin, Cha, Par) k-space."""
    with h5py.File(path, 'r') as f:
        if 'kspace' not in f:
            raise RuntimeError(
                f"No 'kspace' dataset in {path} (found: {list(f.keys())}); "
                f"expected Calgary-Campinas multi-channel raw format."
            )
        raw = f['kspace'][:]

    if np.iscomplexobj(raw):
        ksp = raw.astype(np.complex64)
    else:
        if raw.shape[-1] % 2:
            raise RuntimeError(
                f"Real-valued 'kspace' with odd last axis {raw.shape} — cannot "
                f"de-interleave real/imag coil pairs."
            )
        ksp = (raw[..., ::2] + 1j * raw[..., 1::2]).astype(np.complex64)

    if ksp.ndim != 4:
        raise RuntimeError(
            f"Expected 4D (nx, ny, nz, coils) k-space, got shape {ksp.shape}."
        )

    # CC convention → centred image domain: x is already spatial, and the
    # DC-centred ky-kz planes invert with ifft2(ifftshift(.)) — the
    # pre-ifftshift is required to avoid a half-FOV phase ramp, the missing
    # post-fftshift is their convention (head centred without it).
    img = np.fft.ifft2(np.fft.ifftshift(ksp, axes=(1, 2)), axes=(1, 2))
    del ksp
    # Centred image → pipeline k-space convention (centred DC, shifted FFTs)
    # on all three axes, the exact inverse of utils.kspace_to_image_3d.
    ksp = np.fft.fftshift(
        np.fft.fftn(np.fft.ifftshift(img, axes=(0, 1, 2)), axes=(0, 1, 2)),
        axes=(0, 1, 2),
    ).astype(np.complex64)
    del img

    # (nx, ny, nz, cha) → (Col, Lin, Cha, Par) with the readout (nx) mapped to
    # the partition axis and nz to the readout, so the reconstructed magnitude
    # volume comes out (Col, Lin, Par) = (nz, ny, nx) = (170, 218, 256), the
    # Calgary-Campinas reconstructed-image layout.
    return np.ascontiguousarray(ksp.transpose(2, 1, 3, 0))


def cc_canonical_affine(image_shape, spacing=(1.0, 1.0, 1.0)):
    """Canonical 1 mm-isotropic sagittal RAS affine for a CC359 raw volume.

    CC359 raw ``.h5`` files carry no geometry, and per-subject patient position
    is unrecoverable from them.  This returns a positive-diagonal RAS affine
    (matching the axis convention of the dataset's ``Reconstructed/`` NIfTIs:
    axis0→R slab, axis1→A phase, axis2→S readout) with the given voxel spacing,
    translated so the world origin sits at the volume centre.  It restores the
    correct physical scale and anatomical orientation in viewers; it does NOT
    restore absolute scanner coordinates (that data is not in the file).

    image_shape: (Col, Lin, Par) of the reconstructed magnitude volume.
    """
    s = np.asarray(spacing, dtype=float)
    n = np.asarray(image_shape, dtype=float)
    affine = np.diag([s[0], s[1], s[2], 1.0])
    affine[:3, 3] = -s * (n - 1) / 2.0
    return affine


# ---------------------------------------------------------------------------
# fastMRI (multi-coil, ISMRMRD-headed) loader
# ---------------------------------------------------------------------------

def _parse_fastmri_geometry(hdr_xml):
    """Parse recon matrix and voxel spacing from a fastMRI ISMRMRD header.

    Returns a dict with:
      recon_col, recon_lin : in-plane matrix the readout/phase axes crop to
                             (the reconSpace matrix; removes readout oversampling)
      spacing              : (dx, dy, dz) mm = (readout, phase, slice)

    Falls back to sensible defaults (no crop, 1 mm) if the header is missing or
    unparseable.
    """
    import xml.etree.ElementTree as ET

    geom = {'recon_col': None, 'recon_lin': None, 'spacing': (1.0, 1.0, 1.0)}
    if not hdr_xml:
        return geom
    try:
        xml = hdr_xml.decode() if isinstance(hdr_xml, bytes) else hdr_xml
        enc = ET.fromstring(xml).find('i:encoding', _ISMRMRD_NS)
        rs = enc.find('i:reconSpace', _ISMRMRD_NS)
        ms = rs.find('i:matrixSize', _ISMRMRD_NS)
        fov = rs.find('i:fieldOfView_mm', _ISMRMRD_NS)

        def _f(node, tag):
            return float(node.find(f'i:{tag}', _ISMRMRD_NS).text)

        rc, rl = int(_f(ms, 'x')), int(_f(ms, 'y'))
        dx = _f(fov, 'x') / rc
        dy = _f(fov, 'y') / rl
        dz = _f(fov, 'z')  # reconSpace z FOV = slice thickness (1 encoded slice)
        geom.update(recon_col=rc, recon_lin=rl, spacing=(dx, dy, dz))
    except Exception as e:
        print(f"  Warning: could not parse ISMRMRD geometry ({e}); using defaults.")
    return geom


def load_fastmri_h5(path):
    """Load a fastMRI multi-coil ``.h5`` as TSE-layout k-space + geometry.

    fastMRI stores ``kspace`` as ``(n_slices, n_coils, n_readout, n_phase)``
    complex64 (readout 2x oversampled).  This returns:

      kspace : complex64 ``(Col, Cha, Lin, Sli)`` = (readout, coil, phase, slice),
               matching the tool's 2D multi-slice (TSE) layout so the existing
               RSS / GRAPPA / CS machinery applies unchanged;
      geom   : dict from :func:`_parse_fastmri_geometry` (in-plane crop + spacing).
    """
    with h5py.File(path, 'r') as f:
        if 'kspace' not in f:
            raise RuntimeError(f"No 'kspace' dataset in {path} (fastMRI expected).")
        ks = f['kspace'][:]
        hdr = f['ismrmrd_header'][()] if 'ismrmrd_header' in f else None

    if ks.ndim != 4:
        raise RuntimeError(
            f"Expected 4D (slices, coils, readout, phase) fastMRI k-space, "
            f"got shape {ks.shape}."
        )
    # (Sli, Cha, Col, Lin) → (Col, Cha, Lin, Sli)
    kspace = np.ascontiguousarray(ks.transpose(2, 1, 3, 0)).astype(np.complex64)
    geom = _parse_fastmri_geometry(hdr)
    return kspace, geom


# ---------------------------------------------------------------------------
# fastMRI-prostate diffusion (AXDIFF) loader
# ---------------------------------------------------------------------------

#: Reference EPI readout timing of the released prostate DWI data, used as a
#: fallback when the ISMRMRD trajectoryDescription is missing/unparseable
#: (values hardcoded in the official cai2r/fastMRI_prostate regridding code).
_PROSTATE_DWI_EPI_DEFAULTS = {
    'rampUpTime': 170.0, 'rampDownTime': 170.0, 'flatTopTime': 340.0,
    'acqDelayTime': 50.0, 'numSamples': 200, 'dwellTime': 2.9,
}


def _parse_epi_trajectory(hdr_xml):
    """EPI readout timing from the ISMRMRD ``trajectoryDescription``.

    Returns a dict with ``rampUpTime``, ``rampDownTime``, ``flatTopTime``,
    ``acqDelayTime``, ``numSamples``, ``dwellTime`` (us); falls back to the
    reference prostate-DWI values with a warning if the header lacks them.
    """
    import xml.etree.ElementTree as ET

    params = dict(_PROSTATE_DWI_EPI_DEFAULTS)
    try:
        xml = hdr_xml.decode() if isinstance(hdr_xml, bytes) else hdr_xml
        traj = ET.fromstring(xml).find(
            'i:encoding/i:trajectoryDescription', _ISMRMRD_NS)
        for tag, cast in (('userParameterLong', float),
                          ('userParameterDouble', float)):
            for p in traj.findall(f'i:{tag}', _ISMRMRD_NS):
                name = p.find('i:name', _ISMRMRD_NS).text
                params[name] = cast(p.find('i:value', _ISMRMRD_NS).text)
    except Exception as e:
        print(f"  Warning: could not parse EPI trajectory ({e}); using "
              f"reference prostate-DWI regridding defaults.")
    return params


def load_fastmri_prostate_dwi_h5(path):
    """Load a fastMRI-prostate diffusion ``.h5`` (raw arrays + geometry).

    These files store ``kspace`` as complex64
    ``(averages, slices, coils, ro, pe)`` — 50 averages of an R=2 EPI
    acquisition (odd pe lines sampled) — plus a fully-sampled per-slice
    ``calibration_data`` ``(slices, coils, ro, pe_acs)`` for GRAPPA and
    ``coil_sens_maps`` ``(slices, coils, ro, pe)`` for coil combination.

    Returns ``(kspace, calibration, coil_sens_maps, epi_params, geom)`` with
    ``epi_params`` from :func:`_parse_epi_trajectory` (regridding timing) and
    ``geom`` from :func:`_parse_fastmri_geometry` (recon matrix + spacing).
    """
    with h5py.File(path, 'r') as f:
        kspace = f['kspace'][:]
        calibration = f['calibration_data'][:]
        coil_sens_maps = f['coil_sens_maps'][:]
        hdr = f['ismrmrd_header'][()] if 'ismrmrd_header' in f else None
    return (kspace, calibration, coil_sens_maps,
            _parse_epi_trajectory(hdr), _parse_fastmri_geometry(hdr))


def _parse_pe_padding(hdr_xml):
    """Total phase-encode zero-padding for a prostate T2 file.

    ``(encodedSpace.matrixSize.x - (kspace_encoding_step_1.maximum + 1)) / 2``
    — the reference ``zero_pad_kspace_hdr`` pads the acquired PE lines out to
    the encoded readout width so the image is square before cropping.
    Returns ``0.0`` if the header is missing/unparseable.
    """
    import xml.etree.ElementTree as ET

    try:
        xml = hdr_xml.decode() if isinstance(hdr_xml, bytes) else hdr_xml
        enc = ET.fromstring(xml).find('i:encoding', _ISMRMRD_NS)
        enc_x = int(enc.find('i:encodedSpace/i:matrixSize/i:x',
                             _ISMRMRD_NS).text)
        pe_max = int(enc.find(
            'i:encodingLimits/i:kspace_encoding_step_1/i:maximum',
            _ISMRMRD_NS).text)
        return (enc_x - (pe_max + 1)) / 2.0
    except Exception as e:
        print(f"  Warning: could not parse PE padding ({e}); using 0.")
        return 0.0


def load_fastmri_prostate_t2_h5(path):
    """Load a fastMRI-prostate T2 ``.h5`` (raw arrays + geometry).

    These files store ``kspace`` as complex64
    ``(averages, slices, coils, ro, pe)`` — 3 averages of an R=2 Cartesian
    TSE acquisition with the sampling interleaved across averages — plus a
    fully-sampled per-slice ``calibration_data``
    ``(slices, coils, ro, pe_acs)`` for GRAPPA.  Coil combination is RSS
    (no sensitivity maps in these files).

    """
    with h5py.File(path, 'r') as f:
        kspace = f['kspace'][:]
        calibration = f['calibration_data'][:]
        hdr = f['ismrmrd_header'][()] if 'ismrmrd_header' in f else None
    return (kspace, calibration, _parse_pe_padding(hdr),
            _parse_fastmri_geometry(hdr))


#: NIfTI data-axis -> world-axis assignment of the canonical affine, per
#: ISMRMRD/MosaicMRI ``orientation``: (in-plane axis 0, in-plane axis 1, slice).
#: World axes are RAS: 0 = R, 1 = A, 2 = S.  AXIAL is the historical fastMRI
#: convention (readout/phase in-plane -> R/A, slices -> S).  For SAGITTAL the
#: limb's long axis runs along in-plane axis 0 (-> S) with slices along L-R;
#: for CORONAL it runs along in-plane axis 1 (-> S) with slices along A-P
#: (checked on the MosaicMRI elbow set).
_ORIENTATION_AXES = {
    'AXIAL': (0, 1, 2),
    'SAGITTAL': (2, 1, 0),
    'CORONAL': (0, 2, 1),
}


def fastmri_canonical_affine(image_shape, spacing, orientation='AXIAL'):
    """Canonical RAS affine for a reconstructed fastMRI/MosaicMRI volume.

    image_shape: (axis0, axis1, Sli) of the saved magnitude volume.
    spacing:     voxel size (mm) along those three axes.
    orientation: ``'AXIAL'`` (default; identical to
                 :func:`fastmri_axial_affine`), ``'SAGITTAL'`` or
                 ``'CORONAL'`` (MosaicMRI ``orientation`` attribute).  Unknown
                 values fall back to AXIAL.

    These files carry no absolute slice positions or in-plane direction
    cosines, so the affine is a positive-diagonal permutation with the given
    voxel spacing, centred at the world origin: physically scaled and labelled
    with the right slice plane for viewers, NOT absolute scanner coordinates.
    """
    axes = _ORIENTATION_AXES.get(str(orientation or 'AXIAL').upper(),
                                 _ORIENTATION_AXES['AXIAL'])
    s = np.asarray(spacing, dtype=float)
    n = np.asarray(image_shape, dtype=float)
    affine = np.zeros((4, 4))
    affine[3, 3] = 1.0
    for data_ax, world_ax in enumerate(axes):
        affine[world_ax, data_ax] = s[data_ax]
        affine[world_ax, 3] = -s[data_ax] * (n[data_ax] - 1) / 2.0
    return affine


def fastmri_axial_affine(image_shape, spacing):
    """Canonical axial RAS affine for a reconstructed fastMRI volume.

    image_shape: (Col, Lin, Sli) of the cropped magnitude volume
                 (readout, phase, slice).
    spacing:     (dx, dy, dz) mm for (readout, phase, slice).

    fastMRI files carry no absolute slice positions, so this returns a
    positive-diagonal RAS affine (readout->R, phase->A, slice->S) with the given
    voxel spacing, centred at the world origin.  Physically scaled and axial-
    oriented; not absolute scanner coordinates.  Equivalent to
    :func:`fastmri_canonical_affine` with ``orientation='AXIAL'``.
    """
    return fastmri_canonical_affine(image_shape, spacing, 'AXIAL')


# ---------------------------------------------------------------------------
# MosaicMRI / fastMRI metadata (root attributes + ISMRMRD header)
# ---------------------------------------------------------------------------

def _py(v):
    """HDF5 attribute -> plain Python value (bytes->str, numpy->scalar/list)."""
    if isinstance(v, bytes):
        return v.decode('utf-8', 'replace')
    if isinstance(v, np.ndarray):
        return [_py(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _xml_text(root, path, cast=None):
    node = root.find(path, _ISMRMRD_NS) if root is not None else None
    if node is None or node.text is None:
        return None
    try:
        return cast(node.text) if cast else node.text
    except (TypeError, ValueError):
        return None


def read_fastmri_meta(path):
    """Acquisition metadata of a fastMRI / MosaicMRI ``.h5``.

    Returns a dict (missing items are ``None``) with the ISMRMRD header fields
    every fastMRI-style file carries -- ``vendor``, ``model``,
    ``field_strength_t``, ``frequency_hz``, ``receiver_channels``,
    ``coil_names``, ``patient_position``, ``body_part``, ``study_description``,
    ``protocol_name``, ``tr_ms``, ``te_ms``, ``ti_ms``, ``flip_angle_deg``,
    ``sequence_type``, ``echo_spacing_ms``, ``accel_pe``, ``accel_3d``,
    ``calibration_mode``, ``encoded_matrix``, ``encoded_fov_mm``,
    ``recon_matrix``, ``recon_fov_mm``, ``slice_thickness_mm`` (reconSpace z
    FOV), ``slice_spacing_mm`` (encodedSpace z FOV = thickness + gap) -- plus
    the file layout (``n_slices``, ``n_coils``, ``n_readout``, ``n_phase``)
    and, for MosaicMRI files, the public schema attributes (``is_mosaic``,
    ``schema``, ``anatomy``, ``coarse_anatomy``, ``orientation``,
    ``contrast``, ``acquisition``, ``effective_sampling_acceleration``,
    ``rectangular_kspace``, ``recon_size``, ``max`` ...).  All root attributes
    are also returned verbatim under ``attrs``.  MosaicMRI attributes take
    precedence over the header where both exist (they agree on the elbow set).
    """
    import xml.etree.ElementTree as ET

    with h5py.File(path, 'r') as f:
        attrs = {k: _py(v) for k, v in f.attrs.items()}
        hdr = f['ismrmrd_header'][()] if 'ismrmrd_header' in f else None
        ks = f['kspace'] if 'kspace' in f else None
        shape = tuple(int(x) for x in ks.shape) if ks is not None else None

    meta = {'path': path, 'attrs': attrs,
            'n_slices': None, 'n_coils': None, 'n_readout': None, 'n_phase': None}
    if shape and len(shape) == 4:
        meta.update(n_slices=shape[0], n_coils=shape[1],
                    n_readout=shape[2], n_phase=shape[3])

    root = None
    if hdr is not None:
        try:
            xml = hdr.decode() if isinstance(hdr, bytes) else str(hdr)
            root = ET.fromstring(xml)
        except Exception as e:  # pragma: no cover - malformed header
            print(f"  Warning: could not parse ISMRMRD header ({e}).")
    enc = root.find('i:encoding', _ISMRMRD_NS) if root is not None else None

    def _vec(node_path, cast=float):
        node = enc.find(node_path, _ISMRMRD_NS) if enc is not None else None
        if node is None:
            return None
        vals = [_xml_text(node, f'i:{ax}', cast) for ax in ('x', 'y', 'z')]
        return None if any(v is None for v in vals) else vals

    meta.update(
        vendor=_xml_text(root, 'i:acquisitionSystemInformation/i:systemVendor'),
        model=_xml_text(root, 'i:acquisitionSystemInformation/i:systemModel'),
        field_strength_t=_xml_text(root, 'i:acquisitionSystemInformation/'
                                   'i:systemFieldStrength_T', float),
        receiver_channels=_xml_text(root, 'i:acquisitionSystemInformation/'
                                    'i:receiverChannels', int),
        coil_names=[t for t in (_xml_text(c, 'i:coilName') for c in (
            root.findall('i:acquisitionSystemInformation/i:coilLabel',
                         _ISMRMRD_NS) if root is not None else [])) if t],
        frequency_hz=_xml_text(root, 'i:experimentalConditions/'
                               'i:H1resonanceFrequency_Hz', float),
        patient_position=_xml_text(root, 'i:measurementInformation/'
                                   'i:patientPosition'),
        protocol_name=_xml_text(root, 'i:measurementInformation/'
                                'i:protocolName'),
        tr_ms=_xml_text(root, 'i:sequenceParameters/i:TR', float),
        te_ms=_xml_text(root, 'i:sequenceParameters/i:TE', float),
        ti_ms=_xml_text(root, 'i:sequenceParameters/i:TI', float),
        flip_angle_deg=_xml_text(root, 'i:sequenceParameters/i:flipAngle_deg',
                                 float),
        sequence_type=_xml_text(root, 'i:sequenceParameters/i:sequence_type'),
        echo_spacing_ms=_xml_text(root, 'i:sequenceParameters/i:echo_spacing',
                                  float),
        accel_pe=_xml_text(enc, 'i:parallelImaging/i:accelerationFactor/'
                           'i:kspace_encoding_step_1', int),
        accel_3d=_xml_text(enc, 'i:parallelImaging/i:accelerationFactor/'
                           'i:kspace_encoding_step_2', int),
        calibration_mode=_xml_text(enc, 'i:parallelImaging/i:calibrationMode'),
        trajectory=_xml_text(enc, 'i:trajectory'),
        encoded_matrix=_vec('i:encodedSpace/i:matrixSize', int),
        encoded_fov_mm=_vec('i:encodedSpace/i:fieldOfView_mm'),
        recon_matrix=_vec('i:reconSpace/i:matrixSize', int),
        recon_fov_mm=_vec('i:reconSpace/i:fieldOfView_mm'),
        body_part=None, study_description=None,
    )
    if root is not None:
        for p in root.findall('i:userParameters/i:userParameterString',
                              _ISMRMRD_NS):
            name, val = _xml_text(p, 'i:name'), _xml_text(p, 'i:value')
            if name == 'tBodyPartExamined':
                meta['body_part'] = val
            elif name == 'tStudyDescription':
                meta['study_description'] = val
            elif name == 'tProtocolName' and val and not meta['protocol_name']:
                meta['protocol_name'] = val
    meta['slice_thickness_mm'] = (meta['recon_fov_mm'] or [None] * 3)[2]
    meta['slice_spacing_mm'] = (meta['encoded_fov_mm'] or [None] * 3)[2]

    # --- MosaicMRI public-schema attributes (override the header) ---
    schema = attrs.get('public_schema_version')
    meta['schema'] = schema
    meta['is_mosaic'] = bool(schema and str(schema).lower().startswith('mosaicmri'))
    for key, akey in (('anatomy', 'anatomy'), ('coarse_anatomy', 'coarse_anatomy'),
                      ('orientation', 'orientation'), ('contrast', 'contrast'),
                      ('acquisition', 'acquisition'),
                      ('effective_sampling_acceleration',
                       'effective_sampling_acceleration'),
                      ('rectangular_kspace', 'rectangular_kspace'),
                      ('recon_size', 'recon_size'), ('max', 'max'),
                      ('interleaving_dimension', 'interleaving_dimension'),
                      ('normalization_applied', 'normalization_applied')):
        meta[key] = attrs.get(akey)
    # Number of acquisition "sets" packed into the slice axis.  MosaicMRI
    # stores the two echoes of a Dixon TSE (source_set_count = 2) interleaved
    # along slices: [pos0 set0, pos0 set1, pos1 set0, ...], so a 29-position
    # scan is released as 58 "slices" with alternating contrast (in-phase /
    # opposed-phase).  Plain fastMRI files have one set.
    try:
        meta['n_sets'] = max(1, int(attrs.get('source_set_count', 1) or 1))
    except (TypeError, ValueError):
        meta['n_sets'] = 1
    for key, akey, cast in (('te_ms', 'te_ms', float), ('tr_ms', 'tr_ms', float),
                            ('ti_ms', 'ti_ms', float),
                            ('flip_angle_deg', 'flip_angle_deg', float),
                            ('sequence_type', 'sequence_type', str),
                            ('field_strength_t', 'system_field_strength_T', float),
                            ('vendor', 'system_vendor', str),
                            ('model', 'system_model', str),
                            ('patient_position', 'patient_position', str),
                            ('calibration_mode', 'calibration_mode', str),
                            ('accel_pe', 'parallel_imaging_factor_pe', int),
                            ('accel_3d', 'parallel_imaging_factor_3d', int),
                            ('receiver_channels', 'receiver_channels', int),
                            ('n_slices', 'num_slices', int),
                            ('n_coils', 'num_coils', int)):
        if attrs.get(akey) is not None:
            try:
                meta[key] = cast(attrs[akey])
            except (TypeError, ValueError):
                pass
    if meta['orientation'] is None and meta['is_mosaic'] is False:
        meta['orientation'] = 'AXIAL'   # fastMRI knee/brain: axial by construction
    return meta


def detect_pe_undersampling(kspace, min_acs=8):
    """Acquired phase-encode sampling of a ``(Col, Cha, Lin, Sli)`` k-space.

    MosaicMRI challenge files (and any prospectively accelerated fastMRI-style
    file) ship zero-filled k-space: the skipped phase-encode lines are all
    zero across readout, coils and slices.  Returns a dict:

      sampled   : bool ``(Lin,)`` -- line has any non-zero sample
      n_missing : number of all-zero lines
      factor    : acceleration estimated from the gaps between sampled lines
                  outside the ACS block (median gap; 1 when nothing is missing)
      acs       : ``(lo, hi)`` half-open range of the longest contiguous
                  fully sampled run that contains the k-space centre
                  (``None`` if that run is shorter than ``min_acs`` lines)
    """
    sampled = np.any(kspace != 0, axis=(0, 1, 3))
    n_lin = sampled.size
    res = {'sampled': sampled, 'n_missing': int((~sampled).sum()),
           'factor': 1, 'acs': None}
    if res['n_missing'] == 0:
        res['acs'] = (0, n_lin)
        return res
    c = n_lin // 2
    if sampled[c]:
        lo = c
        while lo > 0 and sampled[lo - 1]:
            lo -= 1
        hi = c + 1
        while hi < n_lin and sampled[hi]:
            hi += 1
        if hi - lo >= min_acs:
            res['acs'] = (lo, hi)
    idx = np.flatnonzero(sampled)
    if res['acs'] is not None:
        lo, hi = res['acs']
        idx = idx[(idx < lo) | (idx >= hi)]
    gaps = np.diff(idx)
    gaps = gaps[gaps > 0]
    if gaps.size:
        res['factor'] = int(round(float(np.median(gaps))))
    return res
