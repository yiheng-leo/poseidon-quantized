"""Refine PPQ gamma and compare SBPQ initialization with the 1-default matrix runs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from quantization.checkpoints import atomic_json
from quantization.experiments import effective_settings
from quantization.runner import parse_args, validate_args
from scripts.isambard_nspwc_ppq_sweep import next_candidate, select
from scripts.isambard_poseidon_matrix import DATASETS, completed, evaluate, quantize, read_json


ROUND = "isambard-1seed-tuning-v1"
SWEEPS = tuple((dataset, bits) for dataset in ("CE-RM", "Wave-Gauss") for bits in (3, 4, 8))
FIRST_GAMMAS = {("CE-RM", 3): "4e-3", ("CE-RM", 8): "8e-8", ("Wave-Gauss", 3): "7e-3"}
MAX_CANDIDATES = 5


def comparison_rows(rows):
    comparisons = {}
    for row in rows:
        ds, method, bits = (row[key] for key in ("dataset", "method", "bits"))
        if row["seed_group"] != "default" or not (
            (method == "sbpq" and bits in (3, 4)) or (method == "ppq" and (ds, bits) in SWEEPS)
        ):
            continue
        path = Path(row["output"])
        if not completed(path) or read_json(path / "experiment.json")["settings"] != row["settings"]:
            raise ValueError(f"Expected a completed run matching the formal manifest: {path}")
        comparisons[ds, method, bits] = row
    return comparisons


def variant(row, path, **changes):
    flags = dict(zip(row["argv"][::2], row["argv"][1::2]))
    flags.update({f"--{key}": str(value) for key, value in changes.items()})
    flags["--save_path"] = str(path)
    argv = [value for pair in flags.items() for value in pair]
    family = row["method"]
    _, args = parse_args(argv, default_method=family, family=family)
    validate_args(args)
    settings = effective_settings(args)
    if settings != {**row["settings"], **changes}:
        raise ValueError(f"Unexpected change to training settings: {path}")
    return {**row, "output": str(path), "reused": False, "argv": argv, "settings": settings}


def sbpq_plan(comparisons):
    rows = []
    for dataset in DATASETS:
        for bits in (3, 4):
            baseline = comparisons[dataset, "sbpq", bits]
            path = Path("results", dataset, ROUND, f"sbpq-traj16-ft10-bit{bits}-default-init{bits}")
            rows.extend(({**baseline, "reused": True}, variant(baseline, path, init_bits=bits)))
    return rows


def ppq_directory(dataset, bits):
    return Path("results", dataset, ROUND, "ppq", f"bit{bits}")


def ppq_points(comparisons, dataset, bits):
    baseline = comparisons[dataset, "ppq", bits]
    anchors = [Path(comparisons[dataset, "ppq", b]["output"]) for b in (3, 4, 8)]
    directory = ppq_directory(dataset, bits)
    points = []
    for path in [*anchors, *sorted(directory.glob("gamma-*"))]:
        if not completed(path):
            continue
        settings = read_json(path / "experiment.json")["settings"]
        gamma = settings["gamma"]
        expected = {**baseline["settings"], "gamma": gamma, "target_bits": settings["target_bits"]}
        if settings != expected:
            raise ValueError(f"PPQ sweep settings differ from formal runs: {path}")
        average = read_json(path / "metadata.json")["quantization"]["avg_weight_bits"]
        if not math.isfinite(average) or not gamma > 0:
            raise ValueError(f"Invalid completed PPQ candidate: {path}")
        points.append({"gamma": gamma, "avg_weight_bits": average, "model_path": str(path)})
    return sorted(points, key=lambda point: point["gamma"])


def candidate(comparisons, points, dataset, bits):
    if len(points) == 3 and (dataset, bits) in FIRST_GAMMAS:
        gamma = FIRST_GAMMAS[dataset, bits]
    else:
        gamma = next_candidate(points, bits)
    path = ppq_directory(dataset, bits) / f"gamma-{float(gamma):.8g}"
    return variant(comparisons[dataset, "ppq", bits], path, gamma=float(gamma))


def refine(comparisons, dataset, bits):
    points = ppq_points(comparisons, dataset, bits)
    for _ in range(MAX_CANDIDATES - (len(points) - 3)):
        if select(points, bits):
            break
        run = candidate(comparisons, points, dataset, bits)
        print(f"PPQ {dataset} target={bits} gamma={run['settings']['gamma']:.8g}", flush=True)
        quantize([run], "ppq", 0)
        points = ppq_points(comparisons, dataset, bits)
    summary = {"dataset": dataset, "target_bits": bits, "matched": select(points, bits),
               "points": points}
    atomic_json(summary, ppq_directory(dataset, bits) / "summary.json")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("plan")
    setup.add_argument("output", type=Path)
    sweep = commands.add_parser("refine")
    sweep.add_argument("index", type=int, choices=range(len(SWEEPS)))
    test = commands.add_parser("evaluate")
    test.add_argument("sbpq_plan", type=Path)
    test.add_argument("index", type=int, choices=range(len(DATASETS)))
    args = parser.parse_args()
    comparisons = comparison_rows(read_json(args.formal))
    if args.command == "plan":
        if args.output.exists():
            raise FileExistsError(args.output)
        rows = sbpq_plan(comparisons)
        for dataset, bits in SWEEPS:
            points = ppq_points(comparisons, dataset, bits)
            if not select(points, bits):
                run = candidate(comparisons, points, dataset, bits)
                print(f"PPQ {dataset} target={bits} first gamma={run['settings']['gamma']:.8g}")
        atomic_json(rows, args.output)
        print(f"Verified {len(rows) // 2} SBPQ controls and initialization variants")
    elif args.command == "refine":
        refine(comparisons, *SWEEPS[args.index])
    else:
        dataset = tuple(DATASETS)[args.index]
        rows = read_json(args.sbpq_plan)
        for ds, bits in SWEEPS:
            if ds == dataset:
                match = select(ppq_points(comparisons, dataset, bits), bits)
                if match:
                    rows.append({"dataset": dataset, "output": match["model_path"]})
        evaluate(rows, dataset)


if __name__ == "__main__":
    main()
