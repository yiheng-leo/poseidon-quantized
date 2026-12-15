"""Run the SafeSVD MPP evaluator once per checkpoint and compare to one FP run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

CAMPAIGN = "isambard-seed42-348-v1"
COMPRESSION = Path("results/MPP") / CAMPAIGN
DEST = COMPRESSION / "evaluation" / "safesvd-val-ongt-v1"
RECEIPT = Path("logs/mpp-seed42-348-v1/jobs.tsv")
PROTOCOL = {
    "protocol": "research_per_file", "split": "val", "eval_obj": "ongt",
    "sampling_seed": 0, "batch_size": 1, "max_batches_per_file": 64,
}
CATEGORIES = {"swe", "incompNS", "compNS", "diffre2d"}


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def plan():
    rows = [row.split() for row in RECEIPT.read_text().splitlines()]
    if len(rows) != 15 or {(m, int(b)) for m, b, _, _, _ in rows} != {
        (m, b) for m in ("awq", "gptq", "brecq", "ppq", "sbpq") for b in (3, 4, 8)
    }:
        raise ValueError("Compression receipt does not cover the expected 15 runs")
    result = [{"label": "fp", "checkpoint": str(Path("models/MPP/MPP_AViT_L").resolve())}]
    for method, bits, seed, job, directory in rows:
        d = Path(directory)
        metadata = json.loads((d / "metadata.json").read_text())
        state = json.loads((d / "run_state.json").read_text())
        model = d / "compressed_model.pt"
        if (state["status"] != "completed" or model.stat().st_size == 0
                or metadata["seed"] != int(seed) or int(seed) != 42
                or metadata["requested_bits"] != int(bits)):
            raise ValueError(f"Invalid compression source {model}")
        result.append({"label": f"{method}-{bits}bit", "method": method,
                       "requested_bits": int(bits), "avg_weight_bits": metadata["avg_weight_bits"],
                       "seed": 42, "compression_job": job, "checkpoint": str(model.resolve())})
    return result


def evaluate(entry, limit, out):
    import torch

    root = Path.cwd()
    sys.path.insert(0, str(root / "SafeSVD"))
    from evaluation.mpp.runtime import _evaluate_mpp_model, _mpp_batch_factory, load_mpp_bundle
    from evaluation.mpp.physics import SOBOLEV_ORDERS

    config = root / "safe_svd/configs/mpp_avit_L_config.yaml"
    fp = root / "models/MPP/MPP_AViT_L"
    start = time.monotonic()
    bundle = load_mpp_bundle(root / "multiple_physics_pretraining", fp, root / "data/raw_data",
                             "cuda", yaml_config=config, config_name="basic_config",
                             batch_size=PROTOCOL["batch_size"])
    source = Path(entry["checkpoint"])
    if entry["label"] != "fp":
        bundle.model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)
    runtime = Path(sys.modules[_evaluate_mpp_model.__module__].__file__)
    identity = {
        "safesvd_commit": subprocess.check_output(["git", "-C", "SafeSVD", "rev-parse", "HEAD"], text=True).strip(),
        "mpp_commit": subprocess.check_output(["git", "-C", "multiple_physics_pretraining", "rev-parse", "HEAD"], text=True).strip(),
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (runtime, runtime.with_name("physics.py"), config, Path(__file__))},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "num_data_workers": int(bundle.params.num_data_workers), "config_name": "basic_config",
    }
    batch_factory = _mpp_batch_factory(bundle, bundle.valid_dataset, labels_from=bundle.train_dataset,
                                       calibration_size=None, seed=PROTOCOL["sampling_seed"], max_batches=limit)
    sample_hashes = defaultdict(Counter)
    counts = Counter()

    def tracked_batches():
        for tagged in batch_factory():
            payload = tagged.payload
            digest = hashlib.sha256()
            digest.update(json.dumps([tagged.category, payload.title, payload.label_indices]).encode())
            for tensor in (payload.history, payload.boundary_conditions, payload.target):
                digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
                digest.update(tensor.contiguous().numpy())
            sample_hashes[(tagged.category, payload.title)][digest.hexdigest()] += 1
            counts[tagged.category] += 1
            if sum(counts.values()) % 64 == 0:
                print("Batches evaluated", dict(counts), flush=True)
            yield tagged

    report = _evaluate_mpp_model(bundle, bundle.model, tracked_batches)
    if set(counts) != CATEGORIES:
        raise ValueError(f"Incomplete PDE categories: {counts}")
    samples = [
        {"category": category, "title": title, "batches": sum(hashes.values()),
         "sha256": hashlib.sha256(json.dumps(sorted(hashes.items())).encode()).hexdigest()}
        for (category, title), hashes in sorted(sample_hashes.items())
    ]
    write(out, {
        "entry": entry, "protocol": {**PROTOCOL, "max_batches_per_file": limit},
        "identity": identity, "sobolev_orders": SOBOLEV_ORDERS, "samples": samples,
        "report": report, "wall_seconds": time.monotonic() - start,
    })
    print("Completed", entry["label"], dict(counts), f"{time.monotonic()-start:.1f}s", flush=True)


def category_metrics(report):
    groups = defaultdict(list)
    for data in report["datasets"].values():
        groups[data["category"]].append(data)
    if set(groups) != CATEGORIES:
        raise ValueError(f"Unexpected categories {groups.keys()}")
    summary = {}
    for category, files in groups.items():
        size = sum(data["batches"] for data in files)
        metrics = set(files[0]) - {"category", "batches"}
        if any(set(data) - {"category", "batches"} != metrics for data in files):
            raise ValueError(f"Metric mismatch in {category}")
        summary[category] = {
            "batches": size, "per_file_groups": len(files),
            **{metric: math.fsum(data[metric] * data["batches"] for data in files) / size
               for metric in sorted(metrics)},
        }
    return summary


def summarize(destination):
    entries = json.loads((destination / "plan.json").read_text())
    results = [json.loads((destination / f'{entry["label"]}.json').read_text()) for entry in entries]
    fp = results[0]
    for entry, result in zip(entries, results, strict=True):
        if (result["entry"] != entry or result["protocol"] != PROTOCOL
                or result["samples"] != fp["samples"]
                or result["identity"] != fp["identity"]
                or result["sobolev_orders"] != fp["sobolev_orders"]):
            raise ValueError(f"Evaluation protocol, identity or sample mismatch for {entry['label']}")
    baseline = category_metrics(fp["report"])
    comparisons = {}
    for record in results[1:]:
        metrics = category_metrics(record["report"])
        comparisons[record["entry"]["label"]] = {
            **record["entry"], "wall_seconds": record["wall_seconds"], "categories": metrics,
            "change_percent": {
                category: {key: 100 * (v / baseline[category][key] - 1)
                           for key, v in values.items()
                           if key not in {"batches", "per_file_groups"} and baseline[category][key] != 0}
                for category, values in metrics.items()
            },
        }
    write(destination / "summary.json", {
        "protocol": PROTOCOL, "identity": fp["identity"], "aggregation": "mean weighted by evaluated batch count",
        "sobolev_orders": fp["sobolev_orders"], "samples": fp["samples"],
        "baseline": baseline, "baseline_wall_seconds": fp["wall_seconds"], "comparisons": comparisons,
    })
    print(f"Verified and compared {len(comparisons)} checkpoints with identical validation samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "evaluate", "summarize"])
    parser.add_argument("--index", type=int)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    if opts.action == "plan":
        DEST.mkdir(parents=True, exist_ok=False)
        write(DEST / "plan.json", plan())
    elif opts.action == "summarize":
        summarize(DEST)
    else:
        entry = json.loads((DEST / "plan.json").read_text())[opts.index]
        suffix = ".smoke.json" if opts.smoke else ".json"
        output = DEST / (entry["label"] + suffix)
        if output.exists():
            raise FileExistsError(output)
        evaluate(entry, 1 if opts.smoke else PROTOCOL["max_batches_per_file"], output)


if __name__ == "__main__":
    main()
