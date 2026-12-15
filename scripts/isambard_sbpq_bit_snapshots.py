"""Plan the NS-PwC snapshot run and evaluate its exports with the existing FP baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantization.checkpoints import atomic_json
from scripts.isambard_poseidon_matrix import DATA, DATASETS, completed, read_json
from scripts.isambard_poseidon_tuning import variant


OUTPUT = Path("results/NS-PwC/isambard-sbpq-bit-snapshots-v1")
REFERENCE = OUTPUT.with_name("isambard-sbpq-steps800-resume-v1") / "comparison.json"


def plan(controls, manifest):
    if manifest.exists() or OUTPUT.exists():
        raise FileExistsError(f"Snapshot experiment already exists: {manifest} or {OUTPUT}")
    (control,) = [row for row in read_json(controls) if row["bits"] == 3 and row["settings"]["total_steps"] == 200]
    source = Path(control["output"])
    if not completed(source) or read_json(source / "experiment.json")["settings"] != control["settings"]:
        raise ValueError(f"Missing completed NS-PwC control: {source}")
    row = variant(control, OUTPUT, target_bits=2.0, init_bits=9, prior_scale=2048.0,
                  total_steps=2000, snapshot_bits="8,7,6,5,4,3", snapshots_per_bit=3)
    atomic_json([{**row, "bits": 2}], manifest)


def evaluate(manifest):
    from SBPQ.bit_snapshots import export_models
    from evaluation.evaluate import build_parser
    from evaluation.poseidon.batch import artifact_identity, evaluation_protocol, load_report, run_batch
    from evaluation.poseidon.evaluate import open_test_dataset
    from quantization.calibration import _fingerprint

    (row,) = read_json(manifest)
    run = Path(row["output"])
    reference = read_json(REFERENCE)
    report = Path(reference["evaluation_report"])
    key = reference["evaluation_profile"]
    dataset_name, _, final_time = DATASETS["NS-PwC"]
    args = build_parser().parse_args([
        "--checkpoint", f"models/poseidon/{dataset_name}", "--dataset", dataset_name,
        "--data_path", str(DATA), "--protocol", "safe-svd", "--split", "test", "--eval_obj", "ongt",
        "--final_time", str(final_time), "--DEV", "cuda", "--batch_size", "256",
        "--physics_batch_size", "10", "--num_workers", "0", "--output_path", str(report),
    ])
    origin = load_report(report, dataset_name)["protocols"][key]["origin_metrics"]
    dataset = open_test_dataset(args)
    actual = _fingerprint(evaluation_protocol(args, dataset))
    del dataset
    if actual != key or not origin or "base_loss" not in origin:
        raise RuntimeError(f"Cannot reuse the existing FP baseline for evaluation profile {key}, found {actual}")
    print(f"Reusing FP base_loss={origin['base_loss']} from {key}", flush=True)
    if not completed(run) or read_json(run / "experiment.json")["settings"] != row["settings"]:
        raise ValueError(f"Snapshot training did not finish with its planned settings: {run}")
    exports = export_models(run)
    args.models = [snapshot["model"] for snapshot in exports["snapshots"]]
    if run_batch(args, report)["profile"] != key:
        raise RuntimeError("Snapshot evaluation did not use the reference profile")

    group = load_report(report, dataset_name)["protocols"][key]
    if group["origin_metrics"] != origin:
        raise RuntimeError("FP baseline changed during evaluation")
    results = {}
    for snapshot in exports["snapshots"]:
        identity = artifact_identity(snapshot["model"])
        item = group["models"][identity["weights"]["path"]]
        loss = item["result"]["metrics"]["base_loss"]
        if (item["artifact"] != identity or item["result"]["avg_weight_bits"] != snapshot["avg_weight_bits"]
                or loss["origin"] != origin["base_loss"]):
            raise RuntimeError(f"Invalid evaluation record for {snapshot['model']}")
        results.setdefault(str(snapshot["target_bits"]), []).append({
            **snapshot, "base_loss_change_percent": loss["change_percent"], "base_loss": loss["compressed"],
        })
    summary = {"evaluation_profile": key, "evaluation_report": str(report), "fp_base_loss": origin["base_loss"],
               "by_target_bits": results, "missing": exports["missing"]}
    atomic_json(summary, run / "snapshot-evaluation.json")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("plan")
    setup.add_argument("controls", type=Path)
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.controls, args.manifest)
    else:
        evaluate(args.manifest)


if __name__ == "__main__":
    main()
