"""Prepare and run the seed-42 SBPQ transfer study against the original FP profiles."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys


CAMPAIGN = "sbpq-transfer-tune-20261213-v1"
ROOT = Path.cwd()
LOG = ROOT / "logs" / CAMPAIGN
PDE_ARM = os.environ.get("SBPQ_TUNE_PDE_ARM") == "1"
if PDE_ARM:
    LOG = LOG / "pde"
VICON_REFERENCE = ROOT / "logs/poseidon-isambard-vicon-sbpq-pair-default-v1"
MPP_REFERENCE = ROOT / "logs/mpp-safesvd-eval-seed42-348-v1"
MPP_FP = ROOT / "results/MPP/isambard-seed42-348-v1/evaluation/safesvd-val-ongt-v1/fp.json"
SCALES = {
    "vicon": {"sbpq": {3: (1e-7, 1e-5), 4: (1e-6, 1e-4), 8: (.001, .05)},
              "sbpq-star": {3: (.03, .3), 4: (.03, .3), 8: (.1, .3)}},
    "mpp": {"sbpq": {3: (.25, 4.), 4: (.25, 4.), 8: (.0625, 4.)},
            "sbpq-star": {3: (.01, 1.), 4: (.01, 1.), 8: (.01, 1.)}},
}
STAGES = ("fast", "scale", "shape", "long")


def read(path):
    return Path(path).read_text()


def load_json(path):
    return json.loads(read(path))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profiles(model):
    rows = []
    for bits in (3, 4, 8):
        for method, grid in SCALES[model].items():
            anchor, other = grid[bits]
            def row(stage, name, scale, steps=800, init=bits, lr=3.75e-5, kappa=150):
                rows.append(dict(stage=stage, name=name, method=method, target_bits=bits, init_bits=init,
                                 likelihood_scale=scale, total_steps=steps, learning_rate=lr, beta_kappa=kappa,
                                 precision_objective="mc_fidelity" if method == "sbpq" else "mc_base_loss",
                                 mc_sobolev_weight=0 if method == "sbpq" else 10, seed=42))
            row("fast", "quick64", anchor, steps=64)
            row("scale", "anchor", anchor)
            row("scale", "alternate", other)
            if method == "sbpq":
                if bits in (3, 8):
                    row("shape", "half-lr", anchor, lr=1.875e-5)
                if bits < 8:
                    row("shape", "kappa-neighbor", anchor, kappa=130 if bits == 3 else 170)
                    row("long", "init8-long", anchor, init=8, steps=4000 if bits == 3 else 2000)
    if PDE_ARM:
        return [dict(r,stage="pde",name="fp-pde-scale",pde_scaling="inverse_fp_training_mse")
                for r in rows if r["name"] == "anchor"]
    return [r for stage in STAGES for r in rows if r["stage"] == stage]


def override(argv, **kwargs):
    result = list(argv)
    for name, value in kwargs.items():
        key = "--" + name
        if key in result:
            result[result.index(key) + 1] = str(value)
        else:
            result.extend([key, str(value)])
    return result


def prepare(model):
    folder = LOG / model
    plan = {"model": model, "campaign": CAMPAIGN, "rows": profiles(model)}
    if model == "vicon":
        ref = load_json(VICON_REFERENCE / "plan.json")
        api = load_module("vicon_reference", VICON_REFERENCE / "launch.py")
        plan.update(fp_reference=ref["fp_reference"], sobolev_orders=ref["sobolev_orders"])
    else:
        fp = load_json(MPP_FP)
        plan.update(fp_reference=str(MPP_FP), sobolev_orders=fp["sobolev_orders"])
    for i, r in enumerate(plan["rows"]):
        r["index"] = i
        bits = r["target_bits"]
        base = ROOT / "results" / model.upper() / CAMPAIGN / r["method"] / f"w{bits}" / r["name"]
        if model == "vicon":
            source = next(x for x in ref["rows"] if x["method"] == r["method"] and x["target_bits"] == bits)
            argv = override(source["argv"], config=folder/"code/configs/sbpq/vicon.json", save_path=base,
                            **{k:r[k] for k in ("init_bits", "total_steps", "learning_rate", "beta_kappa", "likelihood_scale")})
            parsed = api.options(argv)
            artifact = Path(parsed.save_path)
            if not artifact.is_relative_to(base):
                raise ValueError(artifact)
            r.update(argv=argv, artifact=str(artifact), calibration_samples_per_category=source["calibration_samples_per_category"],
                     eval_argv=override(source["eval_argv"], model_path=artifact, output_path=artifact/"evaluation.json"))
        else:
            r["artifact"] = str(base)
        r["evaluation"] = str(Path(r["artifact"]) / "evaluation.json")
    path = folder / "plan.json"
    if path.exists() and load_json(path) != plan:
        raise ValueError(f"Plan changed: {path}")
    if not path.exists():
        write_json(path, plan)
    print("PLANNED", model, len(plan["rows"]), flush=True)


def run(model, index):
    folder = LOG / model
    plan = load_json(folder / "plan.json")
    r = plan["rows"][index]
    d = Path(r["artifact"])
    print("TUNING", json.dumps({k:v for k,v in r.items() if not k.endswith("argv")}), flush=True)
    if model == "vicon":
        api = load_module("vicon_reference", VICON_REFERENCE / "launch.py")
        api.ROUND = folder
        api.run_task("train", index)
        api.run_task("evaluate", index)
        result = load_json(d / "evaluation.json")
        fp = load_json(plan["fp_reference"])
        for cat, metrics in result["metrics"].items():
            for key, item in metrics.items():
                if not math.isclose(item["origin"], fp["metrics"][cat][key]["origin"], rel_tol=1e-5, abs_tol=1e-10):
                    raise ValueError(f"VICON FP mismatch: {cat}/{key}")
        bits = result["avg_weight_bits"]
        changes = {cat:{k:100*(v["compressed"]/v["origin"]-1) for k,v in ms.items() if v["origin"] != 0}
                   for cat,ms in result["metrics"].items()}
    else:
        args = [sys.executable, "-B", "-u", str(folder/"code/scripts/quantize_mpp.py"),
                "--root", str(ROOT), "--method", "sbpq", "--bits", str(r["target_bits"]), "--seed", "42",
                "--output", str(d)]
        for key in ("init_bits", "total_steps", "learning_rate", "beta_kappa", "likelihood_scale", "precision_objective"):
            args.extend(["--" + key.replace("_", "-"), str(r[key])])
        subprocess.run(args, check=True)
        meta = load_json(d/"metadata.json")
        if (load_json(d/"run_state.json")["status"] != "completed" or meta["completed_steps"] != r["total_steps"]
                or meta["sobolev_orders"] != plan["sobolev_orders"] or meta["likelihood"] != r["precision_objective"]
                or meta["likelihood_scale"] != r["likelihood_scale"] or meta["mc_sobolev_weight"] != r["mc_sobolev_weight"]):
            raise ValueError("MPP compressed artifact differs from plan")
        previous = load_json(ROOT/f"results/MPP/isambard-seed42-348-v1/sbpq/{r['target_bits']}bit/plan.json")
        current = load_json(d/"plan.json")
        if any(previous[k] != current[k] for k in ("selection", "split", "checkpoint_sha256", "config_sha256")):
            raise ValueError("MPP calibration data or FP changed")
        api = load_module("mpp_reference", MPP_REFERENCE/"run_eval.py")
        entry = {"label": r["name"], "checkpoint": str(d/"compressed_model.pt"), "method": r["method"],
                 "seed": 42, "requested_bits": r["target_bits"], "avg_weight_bits": meta["avg_weight_bits"]}
        raw = d/"evaluation_raw.json"
        api.evaluate(entry, api.PROTOCOL["max_batches_per_file"], raw)
        record, fp = load_json(raw), load_json(plan["fp_reference"])
        for key in ("protocol", "samples", "identity", "sobolev_orders"):
            if record[key] != fp[key]:
                raise ValueError(f"MPP FP evaluation mismatch: {key}")
        metrics, baseline = api.category_metrics(record["report"]), api.category_metrics(fp["report"])
        changes = {cat:{k:100*(v/baseline[cat][k]-1) for k,v in ms.items()
                        if k not in ("batches","per_file_groups") and baseline[cat][k] != 0}
                   for cat,ms in metrics.items()}
        bits = meta["avg_weight_bits"]
        write_json(d/"evaluation.json", dict(categories=metrics, baseline=baseline, change_percent=changes,
                                             protocol=record["protocol"], samples=record["samples"], avg_weight_bits=bits))
    summary = {k:v for k,v in r.items() if not k.endswith("argv")}
    if r.get("pde_scaling"):
        scales = load_json(d/"fp_pde_scaling.json")
        if (scales["mode"] != r["pde_scaling"] or set(scales["fp_mse"]) != set(plan["sobolev_orders"])
                or scales["global_scale"] != r["likelihood_scale"]):
            raise ValueError("FP calibration weights do not match the study arm")
        summary["fp_pde_scales"] = scales["effective_scales"]
    summary.update(model=model, avg_weight_bits=bits, change_percent=changes, fp_reference=plan["fp_reference"],
                   job=f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}")
    write_json(d/"tuning_result.json", summary)
    print("TUNING_RESULT", bits, d/"tuning_result.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("model", choices=("vicon", "mpp"))
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.model)
    else:
        run(args.model, args.index)
