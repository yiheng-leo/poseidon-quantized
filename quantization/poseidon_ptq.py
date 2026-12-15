"""Sequential calibration and artifact export for GPTQ and AWQ.

The sequential input capture follows SafeSVD's Poseidon collectors. Cache
actual block arguments so attention masks, time conditioning and skip inputs
are preserved when downstream activations are replayed.
"""

from contextlib import contextmanager
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import awq, gptq
from .cache import calibration_cache, record_calibration
from .common import QuantizationResult, forward_model, move_to_device
from .costs import phase
from .grouped_weights import effective_bit_sum
from .layers import prepare_method
from .progress import progress


class _InputCaptured(Exception):
    pass


@contextmanager
def _hooks(modules, observe):
    handles = []
    try:
        for name, module in modules.items():
            def record(mod, inputs, kwargs, name=name):
                observe(name, inputs, kwargs)

            handles.append(module.register_forward_pre_hook(record, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _ordered_units(model, layers, batch, device):
    boundaries = {}
    if model.__class__.__module__ == "scOT.model":
        from scOT.model import ScOTLayer, ScOTPatchMerging, ScOTPatchUnmerging

        boundaries = {name: module for name, module in model.named_modules()
                      if isinstance(module, (ScOTLayer, ScOTPatchMerging, ScOTPatchUnmerging))}
    elif hasattr(model, "quantization_blocks"):
        boundaries = model.quantization_blocks()
    elif isinstance(batch, dict) and "min_ex" in batch:
        from SBPQ.vicon.blocks import build_block_mapping

        boundaries = build_block_mapping(model)[0]
    unit_layers = {}
    for name in layers:
        owner = max((prefix for prefix in boundaries if name.startswith(prefix + ".")),
                    key=len, default=name)
        unit_layers.setdefault(owner, set()).add(name)
    units = {name: model.get_submodule(name) for name in unit_layers}

    executed_units, executed_layers = [], []
    with _hooks(units, lambda name, *_: executed_units.append(name)):
        with _hooks(layers, lambda name, *_: executed_layers.append(name)):
            forward_model(model, batch, device)
    if set(executed_units) != set(units) or set(executed_layers) != set(layers):
        missing = sorted((set(units) - set(executed_units)) | (set(layers) - set(executed_layers)))
        raise ValueError(f"Calibration did not execute the selected quantization modules: {missing}")
    if len(executed_units) != len(units):
        raise ValueError("Sequential PTQ requires each calibration unit to execute once per batch")
    layer_order = tuple(dict.fromkeys(executed_layers))
    return [(name, units[name], {layer: layers[layer] for layer in layer_order if layer in unit_layers[name]})
            for name in executed_units]


def _cache_unit_inputs(model, name, unit, calibration, directory, device):
    """Capture the current input, with the already quantized prefix in place."""
    captured = None

    def capture(_, inputs, kwargs):
        nonlocal captured
        captured = move_to_device((inputs, kwargs), "cpu")
        raise _InputCaptured

    paths = []
    with _hooks({name: unit}, capture):
        for index, batch in enumerate(calibration):
            captured = None
            try:
                forward_model(model, batch, device)
            except _InputCaptured:
                pass
            if captured is None:
                raise ValueError(f"Calibration did not reach {name!r} at batch {index}")
            path = Path(directory) / f"input-{index:05d}.pt"
            torch.save(captured, path)
            paths.append(path)
    return paths


def _rows(inputs, kwargs, features):
    # SafeSVD's Linear collectors use the final axis as the feature axis.
    value = inputs[0] if inputs else kwargs["input"]
    return value.detach().reshape(-1, features).float()


class _Gram:
    """SafeSVD-style streaming uncentered covariance over activation rows."""

    def __init__(self, features, device):
        self.matrix = torch.zeros(features, features, device=device, dtype=torch.float32)
        self.count = 0

    def add(self, rows):
        self.matrix.addmm_(rows.T, rows)
        self.count += len(rows)

    def mean(self):
        if not self.count or not torch.isfinite(self.matrix).all():
            raise ValueError("GPTQ requires finite, nonempty activation statistics")
        return self.matrix.div_(self.count)


class _ActivationSamples:
    def __init__(self, features, device, max_rows, batches):
        self.total = torch.zeros(features, device=device, dtype=torch.float32)
        self.per_batch = math.ceil(max_rows / batches)
        self.max_rows = max_rows
        self.samples = []
        self.count = 0

    def add(self, rows):
        self.total += rows.abs().sum(0)
        self.count += len(rows)
        if len(rows):
            self.samples.append(_sample_rows(rows, self.per_batch).cpu())

    def result(self):
        if not self.count or not torch.isfinite(self.total).all():
            raise ValueError("AWQ requires finite, nonempty activation statistics")
        return _sample_rows(torch.cat(self.samples), self.max_rows).to(self.total.device), self.total / self.count


def _sample_rows(rows, limit):
    if len(rows) <= limit:
        return rows
    indices = torch.arange(limit, device=rows.device) * len(rows) // limit
    return rows.index_select(0, indices)


def _replay(unit, paths, layers, collectors, device):
    def observe(name, inputs, kwargs):
        collectors[name].add(_rows(inputs, kwargs, layers[name].in_features))

    with _hooks(layers, observe):
        for path in paths:
            inputs, kwargs = move_to_device(torch.load(path, map_location="cpu", weights_only=True), device)
            unit(*inputs, **kwargs)


def _gptq_groups(layers):
    # SafeSVD identifies Swin's query/key/value as projections of one input.
    visited = set()
    for name in layers:
        if name in visited:
            continue
        prefix, _, role = name.rpartition(".")
        group = (name,)
        if prefix.endswith("attention.self") and role in {"query", "key", "value"}:
            group = tuple(f"{prefix}.{key}" for key in ("query", "key", "value")
                          if f"{prefix}.{key}" in layers)
        elif prefix.endswith("self_attn") and role in {"q_proj", "k_proj", "v_proj"}:
            group = tuple(f"{prefix}.{key}" for key in ("q_proj", "k_proj", "v_proj")
                          if f"{prefix}.{key}" in layers)
        visited.update(group)
        yield group


def _gptq_weights(unit, paths, layers, args, device):
    for group in _gptq_groups(layers):
        first = group[0]
        stats = _Gram(layers[first].in_features, device)
        _replay(unit, paths, {first: layers[first]}, {first: stats}, device)
        factor = gptq.prepare_hessian(stats.mean(), args.gptq_damp, args.gptq_act_order)
        for name in group:
            layer = layers[name]
            weight, state = gptq.quantize_weight(layer.weight, factor, args.weight_bits, args.ptq_group_size)
            yield name, weight, state


def _awq_weights(unit, paths, layers, args, device):
    stats = {name: _ActivationSamples(layer.in_features, device, args.awq_calibration_rows, len(paths))
             for name, layer in layers.items()}
    _replay(unit, paths, layers, stats, device)
    for name, layer in layers.items():
        rows, mean_abs = stats.pop(name).result()
        clip = name.rsplit(".", 1)[-1] not in {"query", "key", "q_proj", "k_proj"}
        if name.endswith(".input_head.projection"):
            clip = False  # AViT fuses Q/K/V into this projection.
        weight, state = awq.quantize_weight(layer.weight, rows, mean_abs, args.weight_bits,
                                           args.ptq_group_size, clip=clip)
        yield name, weight, state


@torch.no_grad()
def quantize(model, calibration_loader, args, device, work_dir):
    model, layers, _, _, metadata = prepare_method(model, args, device, args.method)
    weights_for_unit = _gptq_weights if args.method == "gptq" else _awq_weights
    state, bit_sum, weight_count = {}, 0.0, 0

    with calibration_cache(calibration_loader, work_dir) as (calibration, directory):
        record_calibration(metadata, calibration)
        units = _ordered_units(model, layers, next(iter(calibration)), device)
        for name, unit, unit_layers in progress(units, desc=f"{args.method.upper()} quantize blocks"):
            with TemporaryDirectory(prefix="unit-", dir=directory) as inputs:
                with phase("reconstruction_cache"):
                    paths = _cache_unit_inputs(model, name, unit, calibration, inputs, device)
                with phase("optimization"):
                    for layer_name, weight, record in weights_for_unit(unit, paths, unit_layers, args, device):
                        layer = layers[layer_name]
                        if not torch.isfinite(weight).all():
                            raise ValueError(f"Non-finite {args.method.upper()} weights for {layer_name}")
                        bit_sum += effective_bit_sum(layer.weight, record["weight_scale"], args.ptq_group_size,
                                                     args.percentile, record.get("input_ratio"))
                        weight_count += layer.weight.numel()
                        layer.weight.copy_(weight)
                        state[layer_name] = move_to_device(record, "cpu")
    metadata.update(
        algorithm=("GPTQ static-group Hessian error compensation" if args.method == "gptq"
                   else "AWQ activation-aware scaling and clipping for Linear weights"),
        avg_weight_bits=bit_sum / weight_count,
        bitwidth_rule="weight-count-weighted log2(FP output-channel percentile range / group step)",
        bitwidth_coordinates="activation_scaled" if args.method == "awq" else "original",
        group_size=args.ptq_group_size,
        calibration_order=("sequential blocks and projections" if args.method == "gptq" else "sequential blocks"),
    )
    return QuantizationResult(model.eval(), metadata, state)
