"""Shared definitions for the Isambard SBPQ* mechanism experiments."""
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean

ROOT = Path.cwd()
CAMPAIGN = "sbpq-star-mechanisms-20261213-v1"
LOG = ROOT / "logs" / CAMPAIGN
OLD = ROOT / "logs/sbpq-transfer-tune-20261213-v1"
VREF = ROOT / "logs/poseidon-isambard-vicon-sbpq-pair-default-v1"
MREF = ROOT / "logs/mpp-safesvd-eval-seed42-348-v1/run_eval.py"
MFP = ROOT / "results/MPP/isambard-seed42-348-v1/evaluation/safesvd-val-ongt-v1/fp.json"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def old_row(model, bits, name, method="sbpq-star"):
    parent = OLD / "pde" if name == "fp-pde-scale" else OLD
    return next(r for r in read(parent / model / "plan.json")["rows"]
                if (r["method"], r["target_bits"], r["name"]) == (method, bits, name))


def vicon_args(bits=3, **overrides):
    from quantization.runner import parse_args, validate_args
    argv = list(old_row("vicon", bits, "anchor")["argv"])
    for key, value in overrides.items():
        flag = "--" + key
        if flag in argv:
            argv[argv.index(flag) + 1] = str(value)
        else:
            argv.extend((flag, str(value)))
    return validate_args(parse_args(argv, default_method="sbpq", family="sbpq")[1])


def metrics(model, actual, fp):
    keys = ("base_loss" if model == "vicon" else "mse", "rel_sobolev")
    if set(fp) != set(actual):
        raise ValueError("PDE categories differ from the FP profile")
    changes = {c: {k: 100 * (v / fp[c][k] - 1) for k, v in rec.items()
                   if k in fp[c] and k not in ("batches", "per_file_groups") and fp[c][k] != 0}
               for c, rec in actual.items()}
    ratios = {k: geometric_mean(actual[c][k] / fp[c][k] for c in fp) for k in keys}
    if not all(math.isfinite(v) for v in ratios.values()):
        raise ValueError("Nonfinite error")
    return dict(categories=actual, fp=fp, change_percent=changes, ratio_to_fp=ratios,
                score=geometric_mean(ratios.values()))


def source_name(model, bits):
    if model == "vicon":
        return "alternate" if bits in (3, 8) else "anchor"
    return "fp-pde-scale" if bits in (3, 8) else "anchor"


def plan():
    rows = []
    def add(model, bits, stage, variant, seed=42, **extra):
        folder = ROOT / "results" / model.upper() / CAMPAIGN / f"w{bits}" / f"s{seed}" / stage / variant
        rows.append(dict(index=len(rows), model=model, bits=bits, stage=stage, variant=variant, seed=seed,
                         output=str(folder), **extra))
    for model in ("vicon", "mpp"):
        for bits in (3, 4, 8):
            src = old_row(model, bits, source_name(model, bits))["artifact"]
            variants = ["replay", "uniform-native", "learned-target", "uniform-target"]
            if bits < 8:
                variants += ["group128-target", "group128-feedback", "gptq-budget"]
                variants += [f"noise-draw-{i}" for i in range(4)]
                if model == "vicon":
                    variants.append("protect-io")
            for name in variants:
                add(model, bits, "grid", name, source=src)
            if model == "mpp" and bits < 8:
                legacy = old_row(model, bits, "anchor", "sbpq")["artifact"]
                for name in ("original-replay", "original-uniform-native"):
                    add(model, bits, "grid", name, source=legacy)
            if model == "vicon":
                add(model, bits, "restore", "layer-families", source=src)
            cfg = dict(reference="label", physical=False, steps=800, init=bits, category="all",
                       calibration=256 if model == "vicon" else 8,
                       likelihood_scale=(0.3 if bits == 8 else 0.03) if model == "vicon" else 0.01)
            def train(name, seed=42, **changes):
                add(model,bits,"train",name,seed,**(cfg | changes))
            train("control")
            train("teacher",reference="fp")
            if bits < 8:
                train("control",7)
                train("teacher",7,reference="fp")
                if model == "vicon":
                    train("label-physical",physical=True)
                    train("teacher-physical",reference="fp",physical=True)
                    train("single-compressible",category="COMPRESSIBLE2D",calibration=768)
                    train("mixed-more",calibration=768)
                else:
                    train("calibration32",calibration=32)
                    steps = 3200 if bits==3 else 2000
                    train("init8",init=8)
                    train("long",steps=steps)
                    train("init8-long",init=8,steps=steps)
    return rows
