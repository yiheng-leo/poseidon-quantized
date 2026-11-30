"""GPTQ's static-group error compensation for Poseidon Linear weights.

Algorithm adapted from IST-DASLab/gptq (Apache-2.0).
"""

import torch

from .grouped_weights import affine_grid, grouped_views, quantize_on_grid


def prepare_hessian(hessian, damp, act_order):
    dead = hessian.diagonal() == 0
    permutation = None
    if act_order:
        permutation = hessian.diagonal().argsort(descending=True, stable=True)
        hessian = hessian.index_select(0, permutation).index_select(1, permutation)
    hessian.diagonal().masked_fill_(dead if permutation is None else dead[permutation], 1)
    hessian.diagonal().add_(damp * hessian.diagonal().mean())
    factor = torch.linalg.cholesky(hessian)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(factor), upper=True)
    return inverse, dead, permutation


def quantize_weight(weight, hessian_factor, bits, group_size):
    # Static groups retain their original column indices under act-order.
    inverse, dead, permutation = hessian_factor
    work = weight.detach().float().clone()
    work[:, dead] = 0
    scales, zeros = [], []
    for group in grouped_views(work, group_size):
        scale, zero = affine_grid(group, bits, include_zero=True)
        scales.append(scale.squeeze(-1))
        zeros.append(zero.squeeze(-1))
    scales = torch.cat(scales, dim=-1)
    zeros = torch.cat(zeros, dim=-1)

    if permutation is not None:
        groups = (permutation // group_size).tolist()
        work = work.index_select(1, permutation)
    else:
        groups = [col // group_size for col in range(work.shape[1])]
    quantized = torch.empty_like(work)
    block_size = 128
    for start in range(0, work.shape[1], block_size):
        stop = min(start + block_size, work.shape[1])
        block = work[:, start:stop]
        errors = torch.empty_like(block)
        for offset, group in enumerate(groups[start:stop]):
            col = start + offset
            value = block[:, offset]
            rounded = quantize_on_grid(value, scales[:, group], zeros[:, group], bits)
            quantized[:, col] = rounded
            error = (value - rounded) / inverse[col, col]
            errors[:, offset] = error
            block[:, offset + 1:] -= error[:, None] * inverse[col, col + 1:stop]
        work[:, stop:] -= errors @ inverse[start:stop, stop:]
    if permutation is not None:
        quantized = quantized.index_select(1, permutation.argsort())
    return quantized, {"weight_scale": scales, "zero_point": zeros}
