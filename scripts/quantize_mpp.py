"""Quantize MPP AViT-L with a seeded, category-balanced PDEBench training subset."""
import argparse
from collections import defaultdict
import copy
import importlib
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import default_collate

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from quantization.checkpoints import atomic_json, file_sha256
from quantization.common import forward_model
from quantization.costs import CostTracker, track
from quantization.grouped_weights import effective_bit_sum
from quantization.mpp import MPPAdapter, quantize_sbpq
from quantization.runner import build_parser
from SBPQ.resume import atomic_save


def calibration(bundle, seed, count, orders):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for group in bundle.train_dataset.sub_dsets:
        for subset in group.get_per_file_dsets():
            groups[subset.get_name()].append(subset)
    if set(groups) != set(orders):
        raise ValueError(f"Expected four PDE categories, got {sorted(groups)}")
    for subsets in groups.values():
        rng.shuffle(subsets)
    batches, selection = [], []
    for i in range(count):
        for category, subsets in groups.items():
            subset = subsets[i % len(subsets)]
            index = rng.randrange(len(subset))
            history, bc, target = default_collate([subset[index]])
            labels = bundle.train_dataset.subset_dict[category]
            batches.append(dict(pixel_values=history, boundary_conditions=bc,
                                state_labels=torch.tensor(labels).unsqueeze(0), target=target,
                                category=category))
            selection.append(dict(category=category, title=subset.title, files=list(map(str, subset.files_paths)),
                                  index=index, shape=list(history.shape[1:])))
    return batches, selection


def settings(opts, destination):
    method = "ppq-layerwise" if opts.method == "ppq" else opts.method
    args = build_parser(default_method=method).parse_args([])
    args.model_type = "mpp"
    args.model_path = str(opts.root / "models/MPP/MPP_AViT_L")
    args.data_path = str(opts.root / "data/raw_data")
    args.save_path = str(destination)
    args.seed = args.calibration_seed = opts.seed
    args.weight_bits = args.init_bits = args.target_bits = args.avg_cap_bits = opts.bits
    args.activation_bits, args.batch_size, args.rec_batchsize = 32, 1, 1
    args.ptq_group_size, args.gptq_damp, args.gptq_act_order = 128, 0.01, False
    args.awq_calibration_rows = 32 if opts.smoke else 512
    args.reconstruction_iterations = 2 if opts.smoke else 5000
    args.epochs = 1 if opts.smoke else 5
    args.mc_samples = 1 if opts.smoke else 10
    args.total_steps = 2 if opts.smoke else 800
    args.learning_rate = 3.75e-5 if method == "sbpq" else 9.1e-4
    if method == "sbpq":
        args.prior_scale = 1.0
        args.sbpq_sobolev_reference = getattr(opts, "sobolev_reference", "label")
        for field in ("likelihood_scale", "init_bits", "total_steps", "learning_rate",
                      "beta_kappa", "precision_objective"):
            value = getattr(opts, field, None)
            if value is not None:
                setattr(args, field, value)
    args.save_every = 100
    return args


def check_same(reference, actual):
    if not torch.isfinite(actual).all() or reference.shape != actual.shape:
        raise ValueError("Invalid MPP prediction")
    rms = (reference - actual).square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-8)
    if rms.item() > 2e-4:
        raise ValueError(f"MPP native/adapter relative RMS mismatch {rms.item():.6g}")
    return rms.item()


def experiment(opts, destination):
    # Select SafeSVD's standalone evaluation package before loading the MPP runtime.
    sys.path.insert(0, str(opts.root / "SafeSVD"))
    from evaluation.mpp.runtime import load_mpp_bundle
    from evaluation.mpp.physics import SOBOLEV_ORDERS
    args = settings(opts, destination)
    cfg = opts.root / "safe_svd/configs/mpp_avit_L_config.yaml"
    bundle = load_mpp_bundle(opts.root / "multiple_physics_pretraining", Path(args.model_path),
                             Path(args.data_path), "cuda", yaml_config=cfg, include_validation=False)
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    batches, selection = calibration(bundle, opts.seed, 1 if opts.smoke else opts.calibration_per_pde, SOBOLEV_ORDERS)
    atomic_json({"settings": vars(args), "selection": selection, "split": "train",
                 "checkpoint_sha256": file_sha256(args.model_path), "config_sha256": file_sha256(cfg)},
                destination / "plan.json")
    native = copy.deepcopy(bundle.model).cpu().eval()
    examples = [b for i, b in enumerate(batches) if i < len(SOBOLEV_ORDERS)]
    with torch.no_grad():
        baseline = [bundle.model(b["pixel_values"].transpose(0, 1).cuda(), b["state_labels"].cuda(),
                                 b["boundary_conditions"].cuda()).cpu() for b in examples]
    model = MPPAdapter(bundle.model, smoke=opts.smoke).eval()
    with torch.no_grad():
        equivalence = [check_same(ref, forward_model(model, b, "cuda").cpu()) for ref, b in zip(baseline, examples)]
    print("MPP FP equivalence", equivalence, flush=True)
    layers = model.quantization_layers()
    if opts.method == "sbpq":
        result = quantize_sbpq(model, batches, args, "cuda", destination, SOBOLEV_ORDERS)
    else:
        module = {"awq": "quantization.poseidon_ptq", "gptq": "quantization.poseidon_ptq",
                  "brecq": "BRECQ.quantize", "ppq": "PPQ.quantize"}[opts.method]
        with TemporaryDirectory(dir=destination) as work:
            result = importlib.import_module(module).quantize(model, batches, args, torch.device("cuda"), work)
    if opts.method == "brecq":
        total = sum(effective_bit_sum(layer.weight, result.state[name]["scale"].to(layer.weight).reshape(-1, 1),
                                      layer.in_features, args.percentile) for name, layer in layers.items())
        result.metadata["avg_weight_bits"] = total / sum(layer.weight.numel() for layer in layers.values())
    bits = float(result.metadata["avg_weight_bits"])
    if not math.isfinite(bits):
        raise ValueError("Non-finite effective bitwidth")
    state = result.model.native_state()
    original = native.state_dict()
    changed = [name for name in state if not torch.equal(original[name], state[name])]
    if len(changed) != len(layers):
        raise ValueError(f"Expected {len(layers)} changed projections, found {len(changed)}")
    atomic_save(state, destination / "compressed_model.pt")
    native.load_state_dict(torch.load(destination / "compressed_model.pt", map_location="cpu", weights_only=True),
                           strict=True)
    native.cuda()
    reload_errors = []
    with torch.no_grad():
        for b in examples:
            pred = native(b["pixel_values"].transpose(0, 1).cuda(), b["state_labels"].cuda(),
                          b["boundary_conditions"].cuda())
            reload_errors.append(check_same(pred, forward_model(result.model, b, "cuda")))
    atomic_save(result.state, destination / "quantization_state.pt")
    atomic_json({**result.metadata, "avg_weight_bits": bits, "requested_bits": opts.bits, "seed": opts.seed,
                 "method": args.method, "model_family": "mpp", "smoke": opts.smoke,
                 "quantized_weights": changed, "quantized_parameters": sum(layer.weight.numel() for layer in layers.values()),
                 "total_parameters": sum(p.numel() for p in native.parameters()),
                 "fp_relative_rms": equivalence, "reload_relative_rms": reload_errors,
                 "packed_integer_weights": False}, destination / "metadata.json")
    print("MPP VERIFIED", opts.method, len(changed), bits, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--method", required=True, choices=["awq", "gptq", "brecq", "ppq", "sbpq"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(3, 4, 8), default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--likelihood-scale", type=float)
    parser.add_argument("--init-bits", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--beta-kappa", type=float)
    parser.add_argument("--precision-objective", choices=("mc_fidelity", "mc_base_loss"))
    parser.add_argument("--sobolev-reference", choices=("label", "fp"), default="label")
    parser.add_argument("--calibration-per-pde", type=int, default=8)
    opts = parser.parse_args()
    if opts.calibration_per_pde < 1 or (opts.sobolev_reference == "fp" and
                                         (opts.method != "sbpq" or opts.precision_objective != "mc_base_loss")):
        parser.error("Require positive calibration size and supervised SBPQ for the FP derivative reference")
    tuning = (opts.likelihood_scale, opts.init_bits, opts.total_steps, opts.learning_rate, opts.beta_kappa)
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in tuning):
        parser.error("SBPQ tuning parameters must be finite and positive")
    if opts.method != "sbpq" and (any(x is not None for x in tuning) or opts.precision_objective):
        parser.error("SBPQ tuning options require --method sbpq")
    opts.root = opts.root.resolve()
    destination = opts.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tracker = CostTracker(destination / "costs.json", "cuda")
    status = "failed"
    atomic_json({"status": "running"}, destination / "run_state.json")
    try:
        with track(tracker):
            experiment(opts, destination)
        status = "completed"
    finally:
        tracker.close(status)
        atomic_json({"status": status}, destination / "run_state.json")


if __name__ == "__main__":
    main()
