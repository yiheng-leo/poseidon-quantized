"""Run one registered SBPQ* experiment or one isolated official MPP evaluation."""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from study import LOG, MFP, MREF, ROOT, VREF, load_module, metrics, old_row, read, vicon_args, write


def eval_mpp(checkpoint, output, bits):
    api = load_module("official_mpp_evaluator", MREF)
    raw_path = output.with_name(output.stem + "-raw.json")
    entry = dict(label="mechanism", checkpoint=str(checkpoint.resolve()), avg_weight_bits=bits)
    api.evaluate(entry, api.PROTOCOL["max_batches_per_file"], raw_path)
    raw, fp = read(raw_path), read(MFP)
    for field in ("protocol", "samples", "identity", "sobolev_orders"):
        if raw[field] != fp[field]:
            raise ValueError(f"MPP {field} differs from FP")
    actual = api.category_metrics(raw["report"])
    result = metrics("mpp", actual, api.category_metrics(fp["report"]))
    write(output, dict(result, actual_bits=bits, profile=raw["protocol"], sobolev_orders=raw["sobolev_orders"],
                       sample_sha256=hashlib.sha256(json.dumps(raw["samples"], sort_keys=True).encode()).hexdigest(),
                       raw_path=str(raw_path), fp_path=str(MFP)))


def validate_artifact(row, path):
    if read(path / "run_state.json")["status"] != "completed" or (path / "compressed_model.pt").stat().st_size == 0:
        raise ValueError(f"Incomplete artifact {path}")
    meta = read(path / "metadata.json")
    if row["model"] == "vicon":
        q = meta["quantization"]
        observed = meta["calibration"]["category_samples"]
        expected_categories = set(read(VREF / "plan.json")["sobolev_orders"])
        if row["category"] != "all":
            expected_categories = {row["category"]}
        expected_ref = "clean_fp_predictions" if row["reference"] == "fp" else "normalized_calibration_labels"
        if (set(observed) != expected_categories or q["mc_sobolev_reference"] != expected_ref
                or bool(q.get("mc_sobolev_space")) != row["physical"]
                or q["sobolev_orders"] != read(VREF / "plan.json")["sobolev_orders"]):
            raise ValueError("VICON objective, Sobolev orders or calibration categories differ from plan")
    else:
        q = meta
        manifest = read(path / "plan.json")
        selection = manifest["selection"]
        observed = Counter(s["category"] for s in selection)
        if (q["mc_sobolev_reference"] != row["reference"] or q["sobolev_orders"] != read(MFP)["sobolev_orders"]
                or q["seed"] != row["seed"] or q["requested_bits"] != row["bits"] or len(observed) != 4):
            raise ValueError("MPP objective or calibration differs from plan")
        if row["seed"] == 42:
            prior = Path(old_row("mpp", row["bits"], "anchor")["artifact"])
            reference = read(prior / "plan.json")["selection"]
            if selection[:min(len(selection),len(reference))] != reference[:len(selection)]:
                raise ValueError("MPP calibration prefix differs from seed-42 control")
    if set(observed.values()) != {row["calibration"]} or q["completed_steps"] != row["steps"] or q["mc_sobolev_weight"] != 10:
        raise ValueError("Calibration count, training steps or Sobolev coefficient differs from plan")
    return float(q["avg_weight_bits"])


def train(row, folder, attempt):
    pointer = folder / "artifact.json"
    if pointer.exists():
        path = Path(read(pointer)["path"])
        return path, validate_artifact(row, path)
    dest = folder / f"artifact-{attempt}"
    if row["model"] == "vicon":
        from SBPQ.vicon.data_utils import build_calibration_loader
        from quantization.runner import run_quantization
        args = vicon_args(row["bits"], config=LOG / "vicon/code/configs/sbpq/vicon.json",
                          save_path=dest, total_steps=row["steps"], init_bits=row["init"],
                          calibration_num=row["calibration"], calibration_seed=row["seed"], seed=row["seed"],
                          likelihood_scale=row["likelihood_scale"])
        args.sbpq_sobolev_reference = row["reference"]
        args.sbpq_physical_relative = row["physical"]
        loader, calibration = build_calibration_loader(args)
        if row["category"] != "all":
            category = row["category"]
            loader.loaders = {category: loader.loaders[category]}
            calibration["categories"] = [category]
        path, _ = run_quantization(args, calibration_loader=loader, calibration_metadata=calibration)
        if not path.resolve().is_relative_to(dest.resolve()):
            raise ValueError(f"Artifact escaped experiment directory: {path}")
    else:
        argv = [sys.executable, "-P", "-B", "-u", str(LOG / "mpp/code/scripts/quantize_mpp.py"),
                "--root", str(ROOT), "--method", "sbpq", "--output", str(dest), "--bits", str(row["bits"]),
                "--seed", str(row["seed"]), "--precision-objective", "mc_base_loss", "--likelihood-scale",
                str(row["likelihood_scale"]), "--total-steps", str(row["steps"]), "--init-bits", str(row["init"]),
                "--sobolev-reference", row["reference"], "--calibration-per-pde", str(row["calibration"])]
        subprocess.run(argv, check=True)
        path = dest
    bits = validate_artifact(row, path)
    write(pointer, dict(path=str(path), actual_bits=bits))
    return path, bits


def vicon_research(row, artifact, folder):
    from study import metrics
    argv = list(old_row("vicon", row["bits"], "anchor")["eval_argv"])
    out = folder / "research-test.json"
    for flag, value in (("--model_path", artifact), ("--output_path", out)):
        argv[argv.index(flag)+1] = str(value)
    subprocess.run([sys.executable, "-P", "-B", "-u", "-m", "SBPQ.vicon.evaluate", *argv], check=True)
    raw = read(out)
    reference = read(read(VREF / "plan.json")["fp_reference"])["metrics"]
    actual, fp = {}, {}
    for category, values in raw["metrics"].items():
        actual[category], fp[category] = {}, {}
        for metric in ("base_loss", "sobolev", "rel_sobolev", "continuity", "vorticity_err"):
            if metric not in reference[category]:
                continue
            item = values[metric]
            expected = reference[category][metric]["origin"]
            if not math.isclose(item["origin"], expected, rel_tol=1e-5, abs_tol=1e-10):
                raise ValueError(f"VICON research FP {category} {metric} changed")
            actual[category][metric], fp[category][metric] = item["compressed"], expected
    if set(actual) != set(reference):
        raise ValueError("VICON test categories do not match reference")
    return dict(metrics("vicon", actual, fp), actual_bits=raw["avg_weight_bits"], raw_path=str(out))


def train_and_score(row, folder, attempt, smoke):
    import torch
    from forward import grid, native_mpp_score, vscore
    artifact, bits = train(row, folder, attempt)
    torch.cuda.empty_cache()
    if row["model"] == "mpp":
        native = native_mpp_score(artifact / "compressed_model.pt", folder, "native-profile", bits)
    else:
        from quantization.artifacts import load_quantized_artifact
        from SBPQ.vicon.data_utils import load_config
        model, _ = load_quantized_artifact(artifact, "cuda")
        native = dict(vscore(model,load_config(vicon_args(row["bits"]))), actual_bits=bits)
        del model
        torch.cuda.empty_cache()
    result = dict(artifact=str(artifact), native=native)
    write(folder / "native.json", native)
    if not smoke:
        result["matched"] = grid(row, artifact, folder, "learned-target")
        write(folder / "matched.json", result["matched"])
        if row["model"] == "vicon":
            result["research_test"] = vicon_research(row, artifact, folder)
    return result


def run(row, smoke=False):
    import torch
    from forward import grid, restore
    folder = Path(row["output"])
    folder.mkdir(parents=True, exist_ok=True)
    attempt = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    job = os.environ.get("SLURM_ARRAY_JOB_ID", attempt)
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        job += "_" + os.environ["SLURM_ARRAY_TASK_ID"]
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "result.json").exists():
            if read(folder / "result.json")["row"] != row:
                raise ValueError("Existing result has a different plan")
            return
        start = time.monotonic()
        status = dict(job=job, row=row, started_utc=datetime.now(timezone.utc).isoformat(),
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
        write(folder / "status.json", dict(status, state="running"))
        print("START", job, row, flush=True)
        try:
            if row["stage"] == "grid":
                result = grid(row, Path(row["source"]), folder, row["variant"])
            elif row["stage"] == "restore":
                result = restore(row, folder)
            else:
                result = train_and_score(row, folder, attempt, smoke)
            status["wall_seconds"] = time.monotonic() - start
            write(folder / "result.json", dict(status, result=result))
            write(folder / "status.json", dict(status, state="completed"))
            print("VERIFIED", folder / "result.json", flush=True)
        except Exception:
            write(folder / "status.json", dict(status, state="failed", error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    action, *params = sys.argv[1:]
    if action == "eval-mpp":
        checkpoint, output, bits = params
        eval_mpp(Path(checkpoint), Path(output), float(bits))
    else:
        rows = read(LOG / "plan.json")["rows"]
        if action == "run":
            run(rows[int(params[0])])
        elif action == "smoke":
            family = params[0]
            row = next(r for r in rows if r["model"] == family and r["bits"] == 3 and r["variant"] == "teacher")
            run(dict(row, steps=3, calibration=64 if family=="vicon" else 8, physical=family=="vicon",
                     variant="gpu-smoke", output=str(LOG / "smoke" / family)), smoke=True)
        else:
            raise ValueError(f"Unknown action {action}")
