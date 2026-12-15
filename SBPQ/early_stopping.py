"""Poseidon SBPQ early stopping on paired calibration windows and actual bits."""
from statistics import median

from quantization.progress import progress_write


BIT_TOLERANCE = 0.05
RELATIVE_LOSS_TOLERANCE = 0.002
WINDOW_CYCLES = 3
REQUIRED_WINDOWS = 3


def optimize_with_early_stopping(trainer, total_steps, target_bits, **optimize_kwargs):
    window_size = WINDOW_CYCLES * len(trainer.frozen_batches)
    required_steps = REQUIRED_WINDOWS * window_size
    interval = [target_bits - BIT_TOLERANCE, target_bits + BIT_TOLERANCE]
    if len(trainer.history) > total_steps:
        raise ValueError("The step limit is below the completed optimizer steps")
    progress_write(f"SBPQ early stopping: up to {total_steps} updates, averaging windows of "
                   f"{window_size} updates by median; actual bits must be in {interval}")
    while True:
        history = trainer.history
        step = len(history)
        average = history[-1]["average_bits"] if history else None
        matched = average is not None and interval[0] <= average <= interval[1]
        medians = []
        if step >= required_steps:
            medians = [
                median(row["total_loss"] for row in history[start:start + window_size])
                for start in range(step - required_steps, step, window_size)
            ]
        changes = [abs(a - b) / max(1.0, abs(a), abs(b)) for a, b in zip(medians, medians[1:])]
        converged = bool(changes) and max(changes) <= RELATIVE_LOSS_TOLERANCE
        if medians or step == total_steps:
            progress_write(f"SBPQ early-stop check at step {step}/{total_steps}: "
                           f"avg_bits={average:.6f}, bit_target_met={matched}, relative_loss_changes={changes}")
        if (converged and matched) or step == total_steps:
            reason = "converged_in_band" if converged and matched else "step_limit"
            progress_write(f"SBPQ stopped at {step}/{total_steps}: {reason}, bit_target_met={matched}")
            return {
                "reason": reason, "max_steps": total_steps, "completed_steps": step,
                "avg_weight_bits": average, "bit_interval": interval, "bit_target_met": matched,
                "loss_converged": converged, "window_steps": window_size,
                "required_windows": REQUIRED_WINDOWS, "relative_loss_tolerance": RELATIVE_LOSS_TOLERANCE,
                "loss_window_medians": medians, "relative_loss_changes": changes,
            }
        next_stop = max(required_steps, (step // window_size + 1) * window_size)
        trainer.optimize(min(total_steps, next_stop), **optimize_kwargs)
