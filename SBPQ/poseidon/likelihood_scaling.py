"""Training-only calibration of the Poseidon MC likelihood weight."""
from math import isfinite


NS_PWC_FP_BASE_LOSS_MODE = "nspwc_fp_base_loss"
NS_PWC_FP_BASE_LOSS = 0.0014613111235314245
NS_PWC_LIKELIHOOD_SCALE = 0.0625
FP_BASE_LOSS_SCALE_FILE = "sbpq_likelihood_scale_calibration.json"

# Measured on the NS-PwC 1-default calibration set, verified by Slurm 8936298.
ANCHOR_CALIBRATION = {
    "traj_num": 16,
    "random_calibration": "n",
    "final_time": 10,
    "time_back": 0,
    "batch_size": 32,
}


def parse_likelihood_scale(value):
    if value == NS_PWC_FP_BASE_LOSS_MODE:
        return value
    if isinstance(value, bool) or value is None:
        raise ValueError("likelihood_scale must be numeric or nspwc_fp_base_loss")
    return float(value)


def validate_fp_base_loss_scaling(args):
    if (args.method != "sbpq" or args.model_type != "poseidon"
            or getattr(args, "precision_objective", "mc_fidelity") not in {"mc_fidelity", "mc_base_loss"}):
        raise ValueError("nspwc_fp_base_loss requires a Poseidon SBPQ MC objective")
    if any(getattr(args, key) != value for key, value in ANCHOR_CALIBRATION.items()):
        options = " ".join(f"--{key} {value}" for key, value in ANCHOR_CALIBRATION.items())
        raise ValueError(f"nspwc_fp_base_loss requires the anchor calibration protocol: {options}")


def calibrate_fp_base_loss_scale(fp_losses, batch_sizes, dataset):
    losses = [float(loss) for loss in fp_losses]
    if len(losses) != len(batch_sizes) or not losses or any(
        not isfinite(loss) or loss < 0 for loss in losses
    ):
        raise ValueError("Invalid FP calibration batch base losses")
    if list(batch_sizes) != [ANCHOR_CALIBRATION["batch_size"]] * 33:
        raise ValueError("nspwc_fp_base_loss requires 1,056 calibration samples in 33 batches")
    samples = sum(batch_sizes)
    fp_loss = sum(n * loss for n, loss in zip(batch_sizes, losses)) / samples
    if not isfinite(fp_loss) or fp_loss <= 0:
        raise ValueError("nspwc_fp_base_loss requires a finite positive FP calibration base loss")
    effective_scale = NS_PWC_LIKELIHOOD_SCALE * (NS_PWC_FP_BASE_LOSS / fp_loss)
    if not isfinite(effective_scale) or effective_scale <= 0:
        raise ValueError("Invalid calibrated MC likelihood scale")
    return {
        "mode": NS_PWC_FP_BASE_LOSS_MODE,
        "anchor_dataset": "fluids.incompressible.PiecewiseConstants",
        "anchor_fp_base_loss": NS_PWC_FP_BASE_LOSS,
        "reference_likelihood_scale": NS_PWC_LIKELIHOOD_SCALE,
        "dataset": dataset,
        "fp_calibration_base_loss": fp_loss,
        "effective_likelihood_scale": effective_scale,
        "calibration_protocol": {"split": "train", "matmul_precision": "high",
                                 **ANCHOR_CALIBRATION},
        "calibration_samples": samples,
        "calibration_batches": len(losses),
    }
