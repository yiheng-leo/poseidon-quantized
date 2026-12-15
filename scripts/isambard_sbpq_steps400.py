"""Prepare and evaluate the paired NS-PwC SBPQ training-budget experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantization.checkpoints import atomic_json
from scripts.isambard_poseidon_matrix import DATA, DATASETS, completed, read_json
from scripts.isambard_poseidon_tuning import variant


OUTPUT = Path("results/NS-PwC/isambard-sbpq-steps400-resume-v1")
OUTPUT_800 = OUTPUT.with_name("isambard-sbpq-steps800-resume-v1")
REPORT = Path("results/NS-PwC/result.json")


def plan(formal, manifest):
    if manifest.exists():
        raise FileExistsError(manifest)
    baselines = {r["bits"]: r for r in read_json(formal)
                 if (r["dataset"], r["method"], r["seed_group"]) == ("NS-PwC", "sbpq", "default")}
    rows = []
    for bits in (3, 4):
        row = baselines[bits]
        path = Path(row["output"])
        settings = row["settings"]
        if not completed(path) or read_json(path / "experiment.json")["settings"] != settings:
            raise ValueError(f"Expected completed steps200 control: {path}")
        if (settings["seed"], settings["random_calibration"], settings["init_bits"],
                settings["total_steps"], settings["target_bits"]) != (1, "n", 8, 200, bits):
            raise ValueError(f"Unexpected control configuration: {path}")
        output = OUTPUT / f"sbpq-traj16-ft10-bit{bits}-default-init8-steps400"
        if output.exists():
            raise FileExistsError(output)
        extended = variant(row, output, total_steps=400)
        extended["argv"].extend(("--resume", str(path)))
        rows.extend(({**row, "reused": True}, extended))
    atomic_json(rows, manifest)


def plan_800(previous, manifest):
    if manifest.exists():
        raise FileExistsError(manifest)
    prior = {(row["bits"], row["settings"]["total_steps"]): row for row in read_json(previous)}
    rows = []
    for bits in (3, 4):
        control, source = (prior[bits, steps] for steps in (200, 400))
        for row in (control, source):
            path = Path(row["output"])
            if not completed(path) or read_json(path / "experiment.json")["settings"] != row["settings"]:
                raise ValueError(f"Expected a completed control matching the manifest: {path}")
        if source["settings"] != {**control["settings"], "total_steps": 400}:
            raise ValueError(f"200- and 400-step controls differ for target {bits}")
        output = OUTPUT_800 / f"sbpq-traj16-ft10-bit{bits}-default-init8-steps800"
        if output.exists():
            raise FileExistsError(output)
        extended = variant(control, output, total_steps=800)
        extended["argv"].extend(("--resume", source["output"]))
        rows.extend(({**control, "reused": True}, {**source, "reused": True}, extended))
    atomic_json(rows, manifest)


def evaluate(manifest):
    from evaluation.evaluate import main as evaluate_models
    from evaluation.poseidon.batch import artifact_identity

    rows = read_json(manifest)
    paths = [Path(row["output"]) for row in rows]
    for path in paths:
        if not completed(path):
            raise RuntimeError(f"Missing completed model: {path}")
    dataset, _, final_time = DATASETS["NS-PwC"]
    evaluation = evaluate_models([
        "--models", *(str(path) for path in paths),
        "--checkpoint", f"models/poseidon/{dataset}", "--dataset", dataset,
        "--data_path", str(DATA), "--protocol", "safe-svd", "--split", "test", "--eval_obj", "ongt",
        "--final_time", str(final_time), "--DEV", "cuda", "--batch_size", "256",
        "--physics_batch_size", "10", "--num_workers", "0", "--output_path", str(REPORT),
    ])
    key = evaluation["profile"]
    profile = read_json(REPORT)["protocols"][key]
    comparisons = {}
    for row, path in zip(rows, paths):
        identity = artifact_identity(path)
        item = profile["models"][identity["weights"]["path"]]
        if item["artifact"] != identity:
            raise ValueError(f"Stale evaluation for {path}")
        result = item["result"]
        comparisons.setdefault(str(row["bits"]), {})[str(row["settings"]["total_steps"])] = {
            "model": str(path),
            "avg_weight_bits": result["avg_weight_bits"],
            "base_loss_change_percent": result["metrics"]["base_loss"]["change_percent"],
        }
    output = {"evaluation_profile": key, "evaluation_report": str(REPORT), "by_target_bits": comparisons}
    last_step = max(row["settings"]["total_steps"] for row in rows)
    extension_roots = {path.parent for row, path in zip(rows, paths) if row["settings"]["total_steps"] == last_step}
    (extension_root,) = extension_roots
    atomic_json(output, extension_root / "comparison.json")
    print(json.dumps(output, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    planner = sub.add_parser("plan")
    planner.add_argument("formal", type=Path)
    continuation = sub.add_parser("plan-800")
    continuation.add_argument("previous", type=Path)
    sub.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.formal, args.manifest)
    elif args.command == "plan-800":
        plan_800(args.previous, args.manifest)
    else:
        evaluate(args.manifest)


if __name__ == "__main__":
    main()
