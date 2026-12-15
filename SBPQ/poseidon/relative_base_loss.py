"""ScOT's supervised loss on the exported rounding grid, with a step-size surrogate gradient."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F

from quantization.checkpoints import atomic_json
from quantization.progress import progress
from SBPQ.resume import fingerprint, restore_rng, rng_state


def supervised_output(model, batch, device):
    from .poseidon_utils import move_poseidon_batch_to_device

    pixels, time, mask, labels = move_poseidon_batch_to_device(batch, device)
    if labels is None:
        raise ValueError("Relative base loss requires calibration labels")
    return model(pixel_values=pixels, time=time, pixel_mask=mask, labels=labels)


def rounded_with_step_gradient(weight, step):
    step = step.to(weight).reshape(-1, 1).clamp_min(1e-12)
    with torch.no_grad():
        normalized = weight / step
        codes = normalized.round()
        rounded = codes * step
        residual = codes - normalized
    # Exact export grid in the forward pass. The identity surrogate for round
    # gives d(S round(W/S))/dS = round(W/S) - W/S.
    return rounded + (step - step.detach()) * residual


class RelativePoseidonBaseLoss(nn.Module):
    def __init__(self, model, frozen_batches, clean_network_outputs, device, **_):
        super().__init__()
        self.model = model
        self.batches = frozen_batches
        self.device = device
        self.fp_losses = [float(value) for value in clean_network_outputs]
        self.batch_sizes = frozen_batches.batch_sizes
        if len(self.fp_losses) != len(self.batch_sizes) or any(not math.isfinite(x) or x < 0 for x in self.fp_losses):
            raise ValueError("Invalid FP calibration base losses")
        self.fp_base_loss = sum(n * loss for n, loss in zip(self.batch_sizes, self.fp_losses)) / sum(self.batch_sizes)
        if self.fp_base_loss <= 0:
            raise ValueError("Relative base loss requires a positive FP calibration baseline")

    def forward(self, step_sizes, batch_index):
        def hook(step):
            def rounded_forward(layer, inputs, _output):
                return F.linear(inputs[0], rounded_with_step_gradient(layer.weight, step), layer.bias)
            return rounded_forward

        handles = []
        try:
            for name, step in step_sizes.items():
                layer = self.model.get_submodule(name)
                handles.append(layer.register_forward_hook(hook(step)))
            out = supervised_output(self.model, self.batches[batch_index], self.device)
        finally:
            for handle in handles:
                handle.remove()
        batch_weight = self.batch_sizes[batch_index] * len(self.batch_sizes) / sum(self.batch_sizes)
        return batch_weight * (out.loss - self.fp_losses[batch_index]) / self.fp_base_loss


def _gradient_norm(loss, steps):
    gradients = torch.autograd.grad(loss, tuple(steps.values()))
    return float(torch.stack([gradient.detach().double().norm() for gradient in gradients]).norm())


def calibrate_precision_scale(trainer, clean_outputs, destination, *, resume=False):
    from .likelihood import PoseidonNetworkLikelihood

    relative = trainer.likelihood
    signature = trainer.training_signature
    reference_scale = trainer.likelihood_scale
    source = Path(__file__).parent
    identity = fingerprint({
        "training": signature, "fp_base_loss": relative.fp_base_loss,
        "implementation": {name: sha256((source / name).read_bytes()).hexdigest()
                           for name in ("relative_base_loss.py", "likelihood.py")},
        "torch_version": str(torch.__version__), "device_type": trainer.device.type,
    })
    if resume and destination.is_file():
        record = json.loads(destination.read_text())
        if record["identity"] != identity:
            raise ValueError("Relative base-loss calibration no longer matches the experiment")
    else:
        reference = PoseidonNetworkLikelihood(
            model=trainer.model, frozen_batches=trainer.frozen_batches, clean_network_outputs=clean_outputs,
            num_mc_samples=signature["num_mc_samples"], eta=signature["eta"], device=trainer.device,
        )
        steps = trainer.get_step_sizes()
        ratios, reference_norms, relative_norms = [], [], []
        saved_rng = rng_state(trainer.device)
        try:
            for index in progress(range(len(relative.fp_losses)), desc="Calibrate SBPQ precision gradients"):
                old_norm = reference_scale * _gradient_norm(reference(steps, index), steps)
                new_norm = _gradient_norm(relative(steps, index), steps)
                if not math.isfinite(old_norm) or not math.isfinite(new_norm):
                    raise FloatingPointError(f"Nonfinite precision gradient at calibration batch {index}")
                if old_norm > 0 and new_norm > 0:
                    ratios.append(old_norm / new_norm)
                    reference_norms.append(old_norm)
                    relative_norms.append(new_norm)
        finally:
            restore_rng(saved_rng, trainer.device)
        if not ratios:
            raise ValueError("Relative base-loss calibration found no positive gradient pairs")
        record = {
            "identity": identity, "fp_calibration_base_loss": relative.fp_base_loss,
            "reference_likelihood_scale": reference_scale, "effective_likelihood_scale": median(ratios),
            "median_reference_weighted_gradient_norm": median(reference_norms),
            "median_relative_gradient_norm": median(relative_norms),
            "paired_batches": len(ratios), "calibration_batches": len(relative.fp_losses),
            "calibration_bits": signature["initial_bits"], "relative_loss_units": "fraction",
        }
        atomic_json(record, destination)
    scale = record["effective_likelihood_scale"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid calibrated precision weight")
    trainer.likelihood_scale = scale
    signature.update(likelihood_scale=scale, relative_base_loss_calibration=fingerprint(record))
    return record
