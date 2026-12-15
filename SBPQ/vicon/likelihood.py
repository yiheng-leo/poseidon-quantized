"""VICON network-wise SBPQ Monte Carlo reconstruction likelihood."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from SBPQ.noise import add_weight_quantization_noise
from quantization.common import move_to_device
from .model_utils import model_forward
from .sobolev import query_fields, supervised_energy, valid_mask


def noisy_forward(model, batch, step_sizes, device):
    handles = []
    try:
        for name, step in step_sizes.items():
            module = model.get_submodule(name)
            if not isinstance(module, nn.Linear) or step.numel() != module.out_features:
                raise ValueError(f"Invalid VICON noisy Linear/step size: {name}")
            def hook(layer, inputs, _output, value=step):
                weight = add_weight_quantization_noise(layer.weight, value, channel_axis=0)
                return F.linear(inputs[0], weight, layer.bias)
            handles.append(module.register_forward_hook(hook))
        return query_fields(model_forward(model, batch, device), batch)
    finally:
        for handle in handles:
            handle.remove()



class ViconNetworkLikelihood(nn.Module):
    """Marginalize noisy VICON draws under reconstruction or supervised loss."""

    def __init__(self, model, frozen_batches, clean_network_outputs, num_mc_samples=10,
                 eta=1e-6, device="cuda", *, supervised_order=None, sobolev_weight=0.0,
                 sobolev_reference="label", physical_relative=False):
        super().__init__()
        self.model, self.batches, self.outputs = model, frozen_batches, clean_network_outputs
        if num_mc_samples < 1 or eta <= 0:
            raise ValueError("VICON MC samples and eta must be positive")
        self.num_mc_samples, self.eta, self.device = num_mc_samples, eta, device
        self.supervised_order, self.sobolev_weight = supervised_order, sobolev_weight
        if sobolev_reference not in ("label", "fp"):
            raise ValueError("Unknown Sobolev reference")
        self.sobolev_reference, self.physical_relative = sobolev_reference, physical_relative

    def forward(self, step_sizes, batch_index, memory_efficient=True):
        batch = move_to_device(self.batches[batch_index], self.device)
        supervised = self.supervised_order is not None
        clean = self.outputs[batch_index].to(self.device) if not supervised or self.sobolev_reference == "fp" else None
        mask = valid_mask(batch)
        names, steps = tuple(step_sizes), tuple(step_sizes.values())
        def score(*values):
            prediction = noisy_forward(self.model, batch, dict(zip(names, values)), self.device)
            if supervised:
                energy = supervised_energy(prediction, batch, mask, self.supervised_order, self.sobolev_weight,
                                           derivative_reference=clean, physical_relative=self.physical_relative)
            else:
                energy = ((prediction - clean).square() * mask).flatten(1).sum(1)
            return -energy / (2 * self.eta)
        scores = [checkpoint(score, *steps, use_reentrant=False, preserve_rng_state=True)
                  if memory_efficient and torch.is_grad_enabled() else score(*steps)
                  for _ in range(self.num_mc_samples)]
        return -(torch.logsumexp(torch.stack(scores), dim=0) - math.log(self.num_mc_samples)).sum()

