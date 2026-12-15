from SBPQ.early_stopping import optimize_with_early_stopping


class ScriptedTrainer:
    def __init__(self, losses, average_bits, completed_steps=0):
        self.frozen_batches = (0, 1)
        self.rows = [{"total_loss": loss, "average_bits": bits} for loss, bits in zip(losses, average_bits)]
        self.history = self.rows[:completed_steps]
        self.optimization_bounds = []

    def optimize(self, steps, **kwargs):
        self.optimization_bounds.append(steps)
        self.history = self.rows[:steps]


def test_stop_requires_two_stable_window_comparisons_and_bit_match():
    # Six updates per window. The first comparison is unstable.
    trainer = ScriptedTrainer([-1000] * 6 + [-990] * 24, [4.05] * 30)
    result = optimize_with_early_stopping(trainer, 30, 4)
    assert trainer.optimization_bounds == [18, 24]
    assert result["reason"] == "converged_in_band"
    assert result["completed_steps"] == 24 and result["bit_target_met"] and result["loss_converged"]
    assert result["loss_window_medians"] == [-990, -990, -990]


def test_stable_loss_cannot_stop_outside_the_bit_interval():
    trainer = ScriptedTrainer([100] * 23, [3.051] * 23)
    result = optimize_with_early_stopping(trainer, 23, 3)
    assert trainer.optimization_bounds == [18, 23]
    assert result["reason"] == "step_limit"
    assert result["completed_steps"] == 23 and not result["bit_target_met"] and result["loss_converged"]


def test_resume_keeps_converged_checkpoint_without_more_updates():
    trainer = ScriptedTrainer([100] * 24, [7.95] * 24, completed_steps=18)
    result = optimize_with_early_stopping(trainer, 24, 8)
    assert not trainer.optimization_bounds
    assert result["reason"] == "converged_in_band"
    assert result["completed_steps"] == 18
