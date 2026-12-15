"""Tune the SBPQ Beta prior multiplier against the final weight-bit budget."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from quantization.checkpoints import atomic_json
from scripts.isambard_nspwc_ppq_sweep import select
from scripts.isambard_poseidon_matrix import completed, quantize, read_json
from scripts.isambard_poseidon_tuning import variant


TARGETS = (3, 4)
SCALES = (2.0, 8.0, 32.0, 128.0)
OUTPUT = Path("results/NS-PwC/isambard-sbpq-prior-scale-v1")
MAX_REFINEMENTS = 3


def candidate(control, directory, scale):
    output = directory / f"prior-{scale:.8g}"
    return variant(control, output, total_steps=800, prior_scale=scale)


def plan(budget_manifest, manifest):
    if manifest.exists():
        raise FileExistsError(manifest)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    budgets = {(row["bits"], row["settings"]["total_steps"]): row for row in read_json(budget_manifest)}
    pairs = {}
    for bits in TARGETS:
        control, source, baseline = (budgets[bits, steps] for steps in (200, 400, 800))
        if baseline["settings"] != {**control["settings"], "total_steps": 800}:
            raise ValueError(f"Invalid 800-step sweep baseline for target {bits}")
        if baseline["settings"]["prior_scale"] != 1.0:
            raise ValueError(f"Expected prior_scale=1 baseline for target {bits}")
        preparation = Path(source["output"]) / "sbpq_preparation.pt"
        if not completed(Path(source["output"])) or not preparation.is_file():
            raise FileNotFoundError(preparation)
        directory = OUTPUT / f"bit{bits}"
        pairs[str(bits)] = {
            "control": control, "baseline": baseline, "preparation": str(preparation),
            "output": str(directory), "coarse": [candidate(control, directory, scale) for scale in SCALES],
        }
    atomic_json(pairs, manifest)


def run_candidate(row, preparation):
    directory = Path(row["output"])
    cache = directory / "sbpq_preparation.pt"
    if not cache.exists() and not (directory / "experiment.json").exists():
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory, prefix=".preparation-") as temporary:
            staged = Path(temporary) / cache.name
            shutil.copyfile(preparation, staged)
            # The quantizer independently verifies the cache identity before using it.
            staged.replace(cache)
    quantize([row], "sbpq", 0)


def completed_points(pair):
    control_settings = pair["baseline"]["settings"]
    paths = [Path(pair["baseline"]["output"]), *Path(pair["output"]).glob("prior-*")]
    points = []
    for path in paths:
        if not completed(path):
            continue
        settings = read_json(path / "experiment.json")["settings"]
        scale = settings["prior_scale"]
        if settings != {**control_settings, "prior_scale": scale}:
            raise ValueError(f"Unexpected sweep settings: {path}")
        average = read_json(path / "metadata.json")["quantization"]["avg_weight_bits"]
        if not math.isfinite(average) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid sweep point: {path}")
        points.append({"prior_scale": scale, "avg_weight_bits": average, "model_path": str(path)})
    return sorted(points, key=lambda point: point["prior_scale"])


def next_scale(points, target):
    midpoint = target - 0.05
    brackets = [
        (left, right) for left, right in zip(points, points[1:])
        if (left["avg_weight_bits"] - midpoint) * (right["avg_weight_bits"] - midpoint) < 0
    ]
    if brackets:
        left, right = min(brackets, key=lambda pair: pair[1]["prior_scale"] / pair[0]["prior_scale"])
        fraction = (midpoint - left["avg_weight_bits"]) / (right["avg_weight_bits"] - left["avg_weight_bits"])
        scale = left["prior_scale"] * (right["prior_scale"] / left["prior_scale"]) ** min(0.8, max(0.2, fraction))
    elif all(point["avg_weight_bits"] > target for point in points):
        scale = min(2048.0, points[-1]["prior_scale"] * 4)
    else:
        scale = max(0.01, points[0]["prior_scale"] / 4)
    scale = float(f"{scale:.8g}")
    return None if any(point["prior_scale"] == scale for point in points) else scale


def refine(pair, target):
    directory = Path(pair["output"])
    for attempt in range(MAX_REFINEMENTS + 1):
        points = completed_points(pair)
        matched = select(points, target)
        closest = min(points, key=lambda point: abs(point["avg_weight_bits"] - target), default=None)
        summary = {"target_bits": target, "match_interval": [target - 0.1, target],
                   "matched": matched, "closest": closest, "points": points}
        atomic_json(summary, directory / "summary.json")
        if matched or not points or attempt == MAX_REFINEMENTS:
            break
        scale = next_scale(points, target)
        if scale is None:
            break
        run_candidate(candidate(pair["control"], directory, scale), pair["preparation"])
    print(json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("plan")
    setup.add_argument("budget_manifest", type=Path)
    coarse = commands.add_parser("coarse")
    coarse.add_argument("index", type=int, choices=range(len(TARGETS) * len(SCALES)))
    search = commands.add_parser("refine")
    search.add_argument("index", type=int, choices=range(len(TARGETS)))
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.budget_manifest, args.manifest)
    elif args.command == "coarse":
        point_index, target_index = divmod(args.index, len(TARGETS))
        pair = read_json(args.manifest)[str(TARGETS[target_index])]
        run_candidate(pair["coarse"][point_index], pair["preparation"])
    else:
        target = TARGETS[args.index]
        refine(read_json(args.manifest)[str(target)], target)


if __name__ == "__main__":
    main()
