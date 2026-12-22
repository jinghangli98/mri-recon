"""Command-line interface for raw MRI reconstruction."""

import argparse
import math


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def nonnegative_int(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def nonnegative_float(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return x


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mri-recon", allow_abbrev=False,
        description="Reconstruct Siemens TWIX (.dat) or raw HDF5 (.h5) k-space into NIfTI.",
    )
    parser.add_argument("-i", "--input", dest="input_file", required=True, metavar="FILE")
    parser.add_argument("-o", "--output", dest="output_file", required=True, metavar="FILE",
                        help="NIfTI output path (.nii or .nii.gz)")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", dest="use_cpu", action="store_true", help="Run on CPU")
    device.add_argument("--gpus", dest="gpu_ids", type=nonnegative_int, nargs="+", metavar="ID",
                        help="CUDA device IDs (default: all available, otherwise CPU)")
    pat = parser.add_argument_group("parallel imaging")
    mode = pat.add_mutually_exclusive_group()
    mode.add_argument("--grappa", dest="grappa_factor", type=positive_int, metavar="R",
                      help="Override the detected phase acceleration")
    mode.add_argument("--no-grappa", action="store_true", help="Skip GRAPPA interpolation")
    pat.add_argument("--grappa-par", type=positive_int, metavar="R",
                     help="Partition acceleration for 3D TWIX acquisitions")

    twix = parser.add_argument_group("Siemens TWIX")
    twix.add_argument("--skip-reorder", action="store_true", help="Preserve 2D acquisition order")
    twix.add_argument("--adc-edge-trim", type=nonnegative_int, default=0, metavar="N",
                      help="Discard N samples at each readout edge before removing oversampling")
    twix.add_argument("--correction-factor", action=argparse.BooleanOptionalAction,
                      help="Apply channel correction factors (default: on for SPACE)")
    twix.add_argument("--raw-filter", action=argparse.BooleanOptionalAction,
                      help="Apply the 3D raw-data filter (default: follow header)")
    twix.add_argument("--pf", dest="pf_mode", choices=["pocs", "zero"], default="pocs",
                      help="3D partial Fourier completion (default: pocs)")
    twix.add_argument("--intensity", choices=["siemens", "norm255", "raw"], default="siemens",
                      help="3D magnitude scaling (default: siemens)")
    twix.add_argument("--bias-correct", choices=["none", "acs", "n4"], default="none",
                      help="3D shading correction (default: none)")
    twix.add_argument("--echo-combine", choices=["separate", "magnitude", "sos"],
                      default="separate", help="Separate echoes, a 4D stack, or root sum of squares")
    twix.add_argument("--mp2rage-all", action="store_true", help="Also write INV1, INV2 and UNI")
    twix.add_argument("--no-uni-denoise", dest="uni_denoise", action="store_false",
                      help="Write MP2RAGE inversion volumes and UNI without denoising")
    twix.add_argument("--uni-reg", type=lambda v: v if v == "auto" else nonnegative_float(v),
                      default="auto", metavar="X", help="MP2RAGE regularization (default: auto)")
    twix.add_argument("--tof-overlap", type=nonnegative_int, metavar="N",
                      help="Overlap between TOF slabs in slices (default: from header)")
    twix.add_argument("--no-stack", action="store_true", help="Save only individual TOF slabs")
    twix.add_argument("--keep-slabs", action="store_true", help="Keep slabs after TOF fusion")

    cs = parser.add_argument_group("3D Siemens compressed-sensing acquisitions")
    cs.add_argument("--cs-lambda", dest="cs_lamda", type=nonnegative_float, default=0.005,
                    metavar="L", help="Wavelet regularization weight (default: 0.005)")
    cs.add_argument("--cs-iters", type=positive_int, default=60, help="Iterations (default: 60)")
    cs.add_argument("--cs-calib-width", type=positive_int, default=24,
                    help="Maximum calibration width (default: 24)")
    cs.add_argument("--cs-espirit-crop", type=nonnegative_float, default=0.95,
                    help="ESPIRiT crop threshold (default: 0.95)")
    cs.add_argument("--cs-coil-combine", choices=["sense", "rss"], default="sense",
                    help="Coil combination (default: sense)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.grappa_factor == 1:
        parser.error("Use --no-grappa to disable GRAPPA or specify a factor of at least 2.")
    if args.cs_espirit_crop > 1:
        parser.error("--cs-espirit-crop must be in [0, 1].")
    from .reconstruct import reconstruct
    try:
        reconstruct(**vars(args))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"mri-recon: {exc}\n")
