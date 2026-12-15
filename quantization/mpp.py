"""MPP AViT-L processor adapters and Sobolev-guided probabilistic quantization."""
from __future__ import annotations

import math
import json
import os
from contextlib import ExitStack
from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from quantization.common import QuantizationResult, forward_model
from quantization.probabilistic import _weight_hooks
from SBPQ.beta_parameters import build_beta_parameters, save_beta_parameters
from SBPQ.trainer import SBPQTrainer, freeze_model_parameters
from SBPQ.vicon.ranges import compute_weight_ranges


class PointwiseProjection(nn.Module):
    def __init__(self, conv):
        super().__init__()
        if conv.kernel_size != (1, 1) or conv.groups != 1 or conv.stride != (1, 1) or conv.padding != (0, 0):
            raise ValueError("Expected a dense pointwise AViT projection")
        self.projection = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None,
                                    device=conv.weight.device, dtype=conv.weight.dtype)
        self.projection.weight = nn.Parameter(conv.weight.detach()[:, :, 0, 0])
        self.projection.bias = conv.bias

    def forward(self, x):
        return self.projection(x.movedim(1, -1)).movedim(-1, 1).contiguous()


class ProcessorBlock(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        core.gradient_checkpointing = False
        self.noise_steps = None

    def forward(self, x, bcs):
        if self.noise_steps:
            layers, steps = self.noise_steps
            # The closure retains this draw's step tensors for checkpoint replay.
            def noisy(a, b):
                with _weight_hooks(layers, steps, noisy=True):
                    return self.core(a, b)
            return checkpoint(noisy, x, bcs, use_reentrant=False)
        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(self.core, x, bcs, use_reentrant=False)
        return self.core(x, bcs)


class MPPAdapter(nn.Module):
    def __init__(self, avit, *, smoke=False):
        super().__init__()
        self.avit = avit
        self.block_count = 1 if smoke else len(avit.blocks)
        for i, block in enumerate(avit.blocks):
            for name, module in list(block.named_modules()):
                if isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1):
                    block.set_submodule(name, PointwiseProjection(module))
            avit.blocks[i] = ProcessorBlock(block)

    def quantization_blocks(self):
        return {f"avit.blocks.{i}": self.avit.blocks[i] for i in range(self.block_count)}

    def quantization_layers(self):
        return {f"{prefix}.{name}": layer for prefix, block in self.quantization_blocks().items()
                for name, layer in block.named_modules() if isinstance(layer, nn.Linear)}

    def forward(self, pixel_values, state_labels, boundary_conditions):
        return self.avit(pixel_values.transpose(0, 1), state_labels, boundary_conditions)

    def native_state(self):
        state = {}
        for name, value in self.avit.state_dict().items():
            name = name.replace(".core.", ".")
            if ".projection." in name:
                name = name.replace(".projection.", ".")
                if name.endswith(".weight"):
                    value = value[:, :, None, None]
            state[name] = value.detach().cpu()
        return state


def sensitivity_loss(pred, batch, order):
    error = pred - batch["target"].to(pred)
    loss = error.square().mean() + error.abs().mean()
    terms = [error]
    for _ in range(order):
        terms = [value.diff(dim=axis) * 128 for value in terms for axis in (-1, -2)]
        loss = loss + sum(value.abs().mean() for value in terms)
    return loss


class MPPLikelihood(nn.Module):
    def __init__(self, model, frozen_batches, clean_network_outputs, num_mc_samples, eta, device,
                 supervised_orders=None, sobolev_reference="label"):
        super().__init__()
        self.model = model
        self.batches, self.targets = frozen_batches, clean_network_outputs
        self.samples, self.eta, self.device = num_mc_samples, eta, device
        self.supervised_orders = supervised_orders
        if sobolev_reference not in ("label", "fp"):
            raise ValueError("Unknown Sobolev reference")
        self.sobolev_reference = sobolev_reference

    def forward(self, step_sizes, batch_index):
        batch, target = self.batches[batch_index], self.targets[batch_index].to(self.device)
        def score(*steps):
            by_name = dict(zip(step_sizes, steps))
            with ExitStack() as cleanup:
                for prefix, block in self.model.quantization_blocks().items():
                    local = {name: by_name[f"{prefix}.{name}"] for name, mod in block.named_modules()
                             if isinstance(mod, nn.Linear)}
                    block.noise_steps = ({name: block.get_submodule(name) for name in local}, local)
                    cleanup.callback(setattr, block, "noise_steps", None)
                prediction = forward_model(self.model, batch, self.device)
            if self.supervised_orders is None:
                energy = (prediction - target).square().flatten(1).sum(1)
            else:
                error = prediction - batch["target"].to(prediction)
                energy = error.square().flatten(1).mean(1)
                terms = [prediction - target if self.sobolev_reference == "fp" else error]
                for _ in range(self.supervised_orders[batch["category"]]):
                    terms = [value.diff(dim=axis) * 128 for value in terms for axis in (-1, -2)]
                    energy = energy + 10 * sum(value.abs().flatten(1).mean(1) for value in terms)
            return -energy / (2 * self.eta)
        scores = [checkpoint(score, *step_sizes.values(), use_reentrant=False) for _ in range(self.samples)]
        return -(torch.logsumexp(torch.stack(scores), dim=0) - math.log(self.samples)).sum()


def quantize_sbpq(model, batches, args, device, destination, orders):
    blocks, layers = model.quantization_blocks(), model.quantization_layers()
    mapping = {name: name.split(".core.", 1)[0] for name in layers}
    counts = {key: sum(layer.weight.numel() for name, layer in layers.items() if mapping[name] == key)
              for key in blocks}
    totals = {key: 0.0 for key in blocks}
    clean, activations = [], {}
    with ExitStack() as hooks:
        def capture(name, module, inputs, output):
            activations[name] = output
        for name, block in blocks.items():
            hooks.callback(block.register_forward_hook(partial(capture, name)).remove)
        for batch in batches:
            pred = forward_model(model, batch, device)
            clean.append(pred.detach().cpu())
            loss = sensitivity_loss(pred, batch, orders[batch["category"]])
            grads = torch.autograd.grad(loss, tuple(activations[k] for k in blocks))
            for key, grad in zip(blocks, grads):
                totals[key] += grad.detach().square().mean().item() / len(batches)
            activations.clear()
            del pred, loss, grads
    if not all(math.isfinite(v) for v in totals.values()):
        raise ValueError("Non-finite MPP block sensitivity")
    beta = build_beta_parameters(totals, args.minimum_bits, args.maximum_bits, args.target_bits,
                                 args.delta_bits, args.beta_kappa, block_parameter_counts=counts)
    beta_file = destination / "sbpq_beta_parameters.pt"
    save_beta_parameters(beta, beta_file)
    ranges = compute_weight_ranges(layers, args.percentile)
    freeze_model_parameters(model)
    objective = args.precision_objective
    trainer = SBPQTrainer(model, batches, clean, ranges, mapping, beta_file,
                          initial_bits=args.init_bits, minimum_bits=args.minimum_bits,
                          maximum_bits=args.maximum_bits, learning_rate=args.learning_rate,
                          num_mc_samples=args.mc_samples, eta=args.eta, prior_scale=args.prior_scale,
                          likelihood_scale=args.likelihood_scale,
                          channel_weights={k: torch.full((v.out_features,), float(v.in_features))
                                           for k, v in layers.items()},
                          device=device, likelihood_factory=MPPLikelihood,
                          likelihood_options={"supervised_orders": orders, "sobolev_reference":
                                              getattr(args, "sbpq_sobolev_reference", "label")}
                          if objective == "mc_base_loss" else {})
    if os.environ.get("SBPQ_FP_PDE_SCALE") == "1":
        from SBPQ.pde_scaling import apply_fp_pde_scaling
        apply_fp_pde_scaling(trainer, batches, clean, destination, "mpp")
    trainer.optimize(args.total_steps, checkpoint_path=destination / "sbpq_checkpoint.pt",
                     save_every=args.save_every)
    (destination / "history.json").write_text(json.dumps(trainer.history, indent=2) + "\n")
    steps = {k: v.detach().cpu() for k, v in trainer.get_step_sizes().items()}
    with torch.no_grad():
        for key, layer in layers.items():
            scale = steps[key].to(layer.weight).view(-1, 1)
            layer.weight.copy_((layer.weight / scale).round() * scale)
    return QuantizationResult(model, {"avg_weight_bits": trainer.calculate_average_bitwidth(parameter_weighted=True),
                              "sobolev_orders": orders, "completed_steps": len(trainer.history),
                              "likelihood": objective, "likelihood_scale": args.likelihood_scale,
                              "mc_sobolev_weight": 10 if objective == "mc_base_loss" else 0,
                              "mc_sobolev_reference": getattr(args, "sbpq_sobolev_reference", "label")
                              if objective == "mc_base_loss" else None,
                              "initial_bits": args.init_bits, "beta_kappa": args.beta_kappa,
                              "learning_rate": args.learning_rate}, {"steps": steps, "sensitivity": totals})
