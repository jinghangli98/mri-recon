# mri-recon

Reconstruct raw MRI k-space from Siemens TWIX (`.dat`) and multi-coil HDF5
(`.h5`) files into NIfTI images. The command reads the acquisition layout,
selects the reconstruction path, and runs on CPU or CUDA.

![Reconstructed slices from six Siemens 7T sequences and four HDF5 datasets](docs/images/inputs.png)

*Top row, from left to right* — MPRAGE, MP2RAGE, T2-weighted SPACE, TOF angiography
and T2-weighted TSE. *Bottom row* — FLAIR, fastMRI brain, M4Raw, Calgary-Campinas
and MosaicMRI.

## Install

Use Python 3.10 or later in a virtual environment. On Linux or macOS, run

```bash
git clone https://github.com/jinghangli98/mri-recon.git
cd mri-recon
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
mri-recon --help
```

The package includes the gGRAPPA implementation. For CUDA, use a PyTorch
build compatible with your GPU and driver. The command defaults to CPU
when CUDA is unavailable.

## Reconstruct a scan

Choose an existing output directory and a filename ending in `.nii.gz` or
`.nii`. Use a new filename for each acquisition to avoid overwriting outputs.

```bash
mri-recon -i mprage.dat -o mprage.nii.gz
mri-recon -i knee.h5 -o knee.nii.gz --cpu
mri-recon -i tof.dat -o angiogram.nii.gz --gpus 0 1
```

The same operation is available in Python.

```python
from mri_recon.reconstruct import reconstruct

reconstruct("scan.dat", "image.nii.gz", use_cpu=True)
```

## Supported inputs

| Acquisition | Reconstruction and output |
| --- | --- |
| Siemens TWIX, 2D TSE and FLAIR | Per-slice GRAPPA when accelerated, Fourier reconstruction and root-sum-of-squares coil combination |
| Siemens TWIX, 3D MPRAGE, SPACE and GRE | GRAPPA along one or both phase-encode axes, partial Fourier completion and reconstruction on the header grid |
| Siemens MP2RAGE | Denoised uniform image with the suffix `_UNI_DEN.nii.gz`. Use `--mp2rage-all` to also save inversion images and the standard UNI |
| Siemens TOF | Reconstruct each slab and fuse overlapping slices. Use `--keep-slabs` to retain individual slabs or `--no-stack` for slabs alone |
| fastMRI brain and knee, MosaicMRI, M4Raw | Complex `kspace` array ordered by slice, coil, readout and phase. Interleaved MosaicMRI sets produce separate `_set1`, `_set2` files |
| Calgary-Campinas (CC359) | Fully sampled 3D multi-coil `kspace` with real and imaginary values interleaved along the last axis |
| fastMRI prostate T2 and diffusion | Dedicated calibration data and per-average reconstruction. Diffusion also writes `_TRACE_B50`, `_B1500` and `_ADC` alongside the b1000 trace |

HDF5 inputs must contain raw k-space in one of these layouts. When absolute
patient position is unavailable, the output uses a canonical affine. CC359
uses 1 mm isotropic spacing. Check orientation and voxel sizes before
registering these images to other scans.

## Reconstruction options

- **Parallel imaging.** The reader detects acceleration from acquired lines.
  TWIX GRAPPA uses a reference scan. Accelerated fastMRI-style data needs a
  contiguous calibration region in the center of k-space. Use `--grappa 2`
  to specify the phase acceleration or `--no-grappa` to skip interpolation.
  The prostate pipelines use their dedicated R=2 calibration.
- **Partial Fourier.** The 3D TWIX path defaults to `--pf pocs`. Choose
  `--pf zero` for zero filling.
- **Multiple echoes.** The default writes a file per echo. Choose
  `--echo-combine magnitude` to stack the echoes in a 4D image or
  `--echo-combine sos` to combine them into one magnitude volume.
- **Intensity.** 3D TWIX magnitude images use scanner scaling when available.
  Select `--intensity raw` for floating-point magnitudes or `--intensity norm255`
  to scale each output to 0–255. The 2D path uses 0–255 scaling.

### Optional dependencies

Install these extras from the repository root as needed.

| Feature | Install | Usage |
| --- | --- | --- |
| N4 bias correction | `python -m pip install '.[n4]'` | Add `--bias-correct n4` to a 3D TWIX command |
| 3D Siemens compressed sensing | `python -m pip install '.[cs]'` | The reader detects the acquisition and uses its measured sampling pattern |
| fastMRI prostate | `python -m pip install '.[prostate]'` | Supply a T2 or diffusion HDF5 file |

For compressed sensing, the default SENSE path prefers BART when available.
Put the `bart` binary on `PATH` or set `BART_PATH` to its location. The
SigPy backend can run on CPU with `--cpu`.

## Tests

The tests create small TWIX and HDF5 measurements locally. No scan download
is required.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```
