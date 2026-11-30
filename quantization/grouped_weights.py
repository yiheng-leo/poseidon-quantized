"""Group-wise affine weight grids and FP-referenced effective bits."""

import torch

from SBPQ.step_sizes import effective_bitwidth_from_step_size


def affine_grid(weight, bits, *, include_zero=False):
    maximum = weight.amax(dim=-1, keepdim=True)
    minimum = weight.amin(dim=-1, keepdim=True)
    if include_zero:
        maximum = maximum.clamp_min(0)
        minimum = minimum.clamp_max(0)
        all_zero = (maximum == 0) & (minimum == 0)
        maximum = maximum.masked_fill(all_zero, 1)
        minimum = minimum.masked_fill(all_zero, -1)
    else:
        # A constant group (including a one-column tail) still needs to span
        # zero so the affine grid can represent the constant exactly.
        constant = maximum == minimum
        maximum = torch.where(constant, maximum.clamp_min(0), maximum)
        minimum = torch.where(constant, minimum.clamp_max(0), minimum)
    max_code = 2 ** bits - 1
    scale = (maximum - minimum).clamp_min(1e-5) / max_code
    zero = (-minimum / scale).round().clamp(0, max_code)
    return scale, zero


def quantize_on_grid(weight, scale, zero, bits):
    codes = (weight / scale).round().add(zero).clamp(0, 2 ** bits - 1)
    return (codes - zero) * scale


def grouped_views(weight, group_size):
    """Yield groups of equal width, keeping a short final group unpadded."""
    full = weight.shape[-1] // group_size * group_size
    if full:
        yield weight[..., :full].unflatten(-1, (-1, group_size))
    if full < weight.shape[-1]:
        yield weight[..., full:].unsqueeze(-2)


def grouped_qdq(weight, bits, group_size):
    weights, scales, zeros = [], [], []
    for group in grouped_views(weight, group_size):
        scale, zero = affine_grid(group, bits)
        weights.append(quantize_on_grid(group, scale, zero, bits).flatten(-2))
        scales.append(scale.squeeze(-1))
        zeros.append(zero.squeeze(-1))
    return torch.cat(weights, dim=-1), torch.cat(scales, dim=-1), torch.cat(zeros, dim=-1)


def effective_bit_sum(weight, scales, group_size, percentile, input_ratio=None):
    """Sum log2(FP output-channel percentile range / group step) over weights."""
    probabilities = weight.new_tensor([percentile, 1 - percentile], dtype=torch.float32)
    group_widths = scales.new_full((scales.shape[1],), group_size)
    group_widths[-1] = weight.shape[1] - (scales.shape[1] - 1) * group_size
    channels_per_chunk = max(1, (1 << 22) // weight.shape[1])
    total = scales.new_zeros((), dtype=torch.float64)
    for chunk, steps in zip(weight.split(channels_per_chunk), scales.split(channels_per_chunk)):
        fp = chunk.float() if input_ratio is None else chunk.float() * input_ratio
        low, high = torch.quantile(fp, probabilities, dim=-1)
        weight_range = (high - low).clamp_min(1e-12)
        bits = effective_bitwidth_from_step_size(weight_range[:, None], steps)
        total += (bits * group_widths).sum(dtype=torch.float64)
    return total.item()
