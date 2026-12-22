"""Exercise pyMapVBVD with small, self-contained Siemens VB measurements."""
import struct

import nibabel as nib
import numpy as np
import pytest

from mri_recon.reconstruct import reconstruct


def write_vb(path, volume, *, series=None):
    """Write two receiver channels, 16 phase lines and four slices or partitions."""
    config = b"""
<ParamLong."NImageCols"> { 16 }
<ParamLong."NImageLins"> { 16 }
<ParamLong."NImagePar"> { 4 }
<ParamLong."RoFOV"> { 16 }
<ParamLong."PeFOV"> { 16 }
<ParamLong."SliceThickness"> { 2 }
"""
    header = struct.pack("<II", 10240, 1) + b"Config\0" + struct.pack("<I", len(config)) + config
    with path.open("wb") as f:
        f.write(header.ljust(10240, b"\0"))
        for index in range(8 if series else 4):
            repeat, z = divmod(index, 4)
            sl, par = (0, z) if volume else (z, 0)
            for line in range(16):
                for channel in range(2):
                    mdh = bytearray(128)
                    struct.pack_into("<III", mdh, 0, 768, 1, 16 * index + line)
                    struct.pack_into("<6H", mdh, 28, 32, 2, line, 0, sl, par)
                    if series:
                        offset = {"echo": 40, "inversion": 46, "slab": 36}[series]
                        struct.pack_into("<H", mdh, offset, repeat)
                    struct.pack_into("<H", mdh, 64, 16)
                    struct.pack_into("<HH", mdh, 76, 8, 2 if volume else 0)
                    struct.pack_into("<7fH", mdh, 96, 0, 0, sl * 2, 0, 0, 0, 1, channel)
                    f.write(mdh)
                    samples = np.zeros(32, dtype="<c8")
                    samples[16] = (channel + 1) * (sl + 1) if line == 8 and par in (0, 2) else 0
                    samples[15] = 0.1 * (repeat + 1)
                    f.write(samples.tobytes())
        end = bytearray(128)
        struct.pack_into("<I", end, 0, 128)
        struct.pack_into("<I", end, 20, 1)
        f.write(end)


@pytest.mark.parametrize("volume", [False, True])
def test_twix_reconstruction(tmp_path, volume):
    source = tmp_path / "measurement.dat"
    output = tmp_path / "image.nii.gz"
    write_vb(source, volume)
    reconstruct(source, output, use_cpu=True, skip_reorder=True, intensity="norm255")
    img = nib.load(output)
    assert img.shape == (16, 16, 4)
    assert np.isfinite(img.get_fdata()).all()
    assert img.get_fdata().max() == 255
    assert np.allclose(img.header.get_zooms(), (1, 1, 2))


@pytest.mark.parametrize("series", ["echo", "inversion", "slab"])
def test_twix_volume_sets(tmp_path, series):
    source = tmp_path / "multi.dat"
    out = tmp_path / "multi.nii.gz"
    write_vb(source, True, series=series)
    reconstruct(source, out, use_cpu=True, echo_combine="magnitude",
                intensity="norm255", tof_overlap=1)
    if series == "inversion":
        out = tmp_path / "multi_UNI_DEN.nii.gz"
    image = nib.load(out)
    assert image.shape == {"echo": (16, 16, 4, 2), "inversion": (16, 16, 4),
                           "slab": (16, 16, 7)}[series]
    assert np.isfinite(image.get_fdata()).all()
    assert list(tmp_path.glob("*.nii.gz")) == [out]
