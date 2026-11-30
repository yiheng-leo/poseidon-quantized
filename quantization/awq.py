"""Activation-aware scaling and clipping for individual Poseidon Linear layers.

Search adapted from MIT HAN Lab's llm-awq (MIT).
"""

import torch
import torch.nn.functional as F

from .grouped_weights import affine_grid, grouped_qdq, grouped_views, quantize_on_grid


def _scale_search(weight, rows, mean_abs, bits, group_size):
    reference = F.linear(rows, weight)
    best_error = float("inf")
    best_scale, best_ratio = None, None
    for index in range(20):
        ratio = index / 20
        scale = mean_abs.pow(ratio).clamp_min(1e-4)
        scale = scale / (scale.max() * scale.min()).sqrt()
        transformed, _, _ = grouped_qdq(weight * scale, bits, group_size)
        output = F.linear(rows / scale, transformed)
        error = (output - reference).square().mean().item()
        if error < best_error:
            best_error, best_scale, best_ratio = error, scale, ratio
    if best_scale is None:
        raise ValueError("AWQ scale search produced no finite candidate")
    return best_scale, best_ratio


def _clip_groups(weight, rows, bits, group_size):
    clipped = []
    for weights, activations in zip(grouped_views(weight, group_size), grouped_views(rows, group_size)):
        inputs = activations.permute(1, 2, 0).contiguous()
        blocks = []
        for block in weights.split(128):
            group_weights = block.transpose(0, 1).contiguous()
            maximum = group_weights.abs().amax(dim=-1, keepdim=True)
            best = maximum.clone()
            errors = torch.full_like(maximum, float("inf"))
            reference = group_weights @ inputs
            for index in range(10):
                limit = maximum * (1 - index / 20)
                candidate = group_weights.clamp(-limit, limit)
                scale, zero = affine_grid(candidate, bits)
                quantized = quantize_on_grid(candidate, scale, zero, bits)
                loss = (quantized @ inputs - reference).square().mean(dim=-1, keepdim=True)
                improved = loss < errors
                errors = torch.where(improved, loss, errors)
                best = torch.where(improved, limit, best)
            blocks.append(group_weights.clamp(-best, best).transpose(0, 1))
        clipped.append(torch.cat(blocks).flatten(-2))
    return torch.cat(clipped, dim=-1)


def quantize_weight(weight, rows, mean_abs, bits, group_size, *, clip):
    weight = weight.detach().float()
    input_ratio, ratio = _scale_search(weight, rows, mean_abs, bits, group_size)
    transformed = weight * input_ratio
    if clip:
        transformed = _clip_groups(transformed, rows / input_ratio, bits, group_size)
    quantized, scales, zeros = grouped_qdq(transformed, bits, group_size)
    # Folding the inverse scale into the dequantized weights preserves the
    # scaled Linear exactly without changing ScOT's residual/norm topology.
    return quantized / input_ratio, {
        "weight_scale": scales, "zero_point": zeros, "input_ratio": input_ratio,
        "search_ratio": ratio, "clipping_applied": clip,
    }
