#!/usr/bin/env python3
"""Render the canonical Poseidon test matrices as a three-seed LaTeX table."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

DATASETS = {
    "NS-PwC": (20, ("base_loss", "sobolev_s012", "continuity", "vorticity_err")),
    "CE-RM": (20, ("base_loss", "sobolev_s01")),
    "Wave-Gauss": (15, ("base_loss", "sobolev_s01")),
}
SEEDS = (1, 7, 42)
RATIOS = {0.25: "1/4", 0.125: "1/8", 0.09375: "3/32"}
QUANT_METHODS = {
    "awq": "AWQ", "gptq": "GPTQ", "brecq": "BRECQ", "ppq": "PPQ", "sbpq": "SBPQ",
    "sbpq10": r"SBPQ$^{*}$",
}
SEED_LABELS = {"default": 1, "1-default": 1, "7-7": 7, "42-42": 42, "seed7": 7, "seed42": 42}


def load(path):
    return json.loads(path.read_text())


def matches_file(record, expected=None):
    path = Path(record["path"])
    if expected is not None and path != expected:
        return False
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    fields = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}
    return all(key not in record or record[key] == value for key, value in fields.items())


def registered_runs(root, dataset):
    def plan(name):
        return load(root / "logs" / f"poseidon-isambard-{name}-v1" / "plan.json")

    ptq = plan("ptq-baselines-3seed")["datasets"][dataset]
    safe = plan("safe-svd-3seed")["datasets"][dataset]
    sbpq = plan("sbpq-3seed-budget")
    sob = plan("sbpq-mc-base-loss-sobolev10-3seed")
    profile = ptq["evaluation_profile"]["id"]
    if {safe["evaluation"]["profile"], sbpq["evaluation"][dataset]["id"],
        sob["datasets"][dataset]["evaluation"]["id"]} != {profile}:
        raise ValueError(f"Different evaluation profiles in the plans for {dataset}")

    runs = {}

    def add(method, target, seed, output):
        key = (method, target, int(SEED_LABELS.get(seed, seed)))
        path = (root / output / "compressed_model.pt").resolve()
        if key in runs and runs[key] != path:
            raise ValueError(f"Ambiguous artifact for {dataset} {key}")
        runs[key] = path

    for row in ptq["rows"]:
        add(row["method"], row["bits"], row["seed_group"], row["output"])
    for row in load(root / "logs" / "poseidon-isambard-3seed-v1-plan.json"):
        if row["method"] == "ppq" and row["dataset"] == dataset:
            add("ppq", row["bits"], row["seed_group"], row["output"])
    for row in sbpq["rows"]:
        if row["dataset"] == dataset:
            add("sbpq", row["bits"], row["seed_group"], row["output"])
            add("sbpq", row["bits"], 1, row["reference"])
    for row in sob["datasets"][dataset]["rows"]:
        add("sbpq10", row["bits"], row["seed"], row["output"])
    if dataset == "Wave-Gauss":
        for row in sob["reused_wave_gauss"]:
            add("sbpq10", row["bits"], 1, row["output"])
    for row in safe["rows"]:
        if row["selector"] == "safe":
            add("safe-safe", float(row["ratio"]), row["seed"], row["output"])
    return profile, ptq["evaluation_profile"]["fp_base_loss"], runs


def collect(root, epsilon):
    measurements, bitwidths, sizes = {}, {}, {}
    origin_sizes, provenance = {}, []
    for dataset, (final_time, metric_keys) in DATASETS.items():
        profile, expected_fp, runs = registered_runs(root, dataset)
        report = load(root / "results" / dataset / "result.json")["protocols"][profile]
        settings, origin = report["settings"], report["origin_metrics"]
        expected = {"protocol": "safe-svd", "split": "test", "eval_obj": "ongt",
                    "final_time": final_time, "batch_size": 256, "physics_batch_size": 10}
        if any(settings[k] != v for k, v in expected.items()) or not math.isclose(origin["base_loss"], expected_fp):
            raise ValueError(f"Unexpected FP baseline or evaluation settings for {dataset} {profile}")
        provenance.append(f"% {dataset} profile {profile}")
        for (method, target, seed), path in sorted(runs.items()):
            key = (dataset, method, target, seed)
            if method.startswith("safe-"):
                counts = load(path.with_name("parameter_counts.json"))
                before = counts["model_parameters_before"]
                if origin_sizes.setdefault(dataset, before) != before:
                    raise ValueError(f"Inconsistent original parameter counts for {dataset}")
                sizes[key] = counts["model_parameters_after"]

            record = report["models"].get(str(path))
            if not record:
                print(f"Missing evaluation: {dataset} {method} {target} seed {seed}", file=sys.stderr)
                continue
            artifact = record["artifact"]
            metadata = artifact.get("metadata")
            weight_state = artifact.get("weight_state")
            if (not matches_file(artifact["weights"], path)
                or metadata and not matches_file(metadata, path.with_name("metadata.json"))
                or weight_state and not matches_file(weight_state, path.with_name("quantization_state.pt"))
                or any(not matches_file(f) for f in artifact.get("weight_reference") or ())):
                print(f"Stale evaluation: {dataset} {method} {target} seed {seed}", file=sys.stderr)
                continue
            result = record["result"]
            if result.get("avg_weight_bits") is not None:
                bitwidths[key] = result["avg_weight_bits"]
            for metric in metric_keys:
                pair = result["metrics"].get(metric, {})
                base, compressed = origin.get(metric), pair.get("compressed")
                if base is None or compressed is None or not (math.isfinite(base) and math.isfinite(compressed)):
                    continue
                if not math.isclose(pair["origin"], base, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(f"Metric FP baseline differs for {path} {metric}")
                if abs(base) + epsilon > 0:
                    measurements[key + (metric,)] = 100 * abs(compressed - base) / (abs(base) + epsilon)
    return measurements, bitwidths, sizes, origin_sizes, provenance


def summary(values, decimals, unit=""):
    if len(values) < len(SEEDS):
        return rf"\textemdash{{}}$^{{{len(values)}/3}}$"
    return "$" + rf"{mean(values):.{decimals}f}\pm{stdev(values):.{decimals}f}" + "$" + unit


def latex(measurements, bitwidths, sizes, origin_sizes, provenance, decimals, epsilon):
    def row(cells):
        return " & ".join(cells) + r" \\"

    def model_row(setting, label, method, target):
        cells = [setting, label]
        for dataset, (_, metrics) in DATASETS.items():
            keys = [(dataset, method, target, seed) for seed in SEEDS]
            if method == "safe-safe":
                cells.append(summary([sizes[k] / 1e6 for k in keys if k in sizes], 3, " M"))
            else:
                cells.append(summary([bitwidths[k] for k in keys if k in bitwidths], 3))
            for metric in metrics:
                values = [measurements[k + (metric,)] for k in keys if k + (metric,) in measurements]
                cells.append(summary(values, decimals, r"\%"))
        return row(cells)

    yield "% Requires booktabs and graphicx."
    yield from provenance
    yield r"\begin{table*}[t]"
    yield r"\centering"
    yield r"\caption{Poseidon SAFE-SVD test results. Metrics report the mean $\pm$ sample standard deviation of absolute relative changes over three seeds (default, 7, 42). Nominal ratios of $1/4$, $1/8$, and $3/32$ correspond to 8, 4, and 3 bits relative to FP32. Each dataset's Size column shows effective weight bits for quantization and millions of model parameters for SAFE-SVD and FP32. SAFE-SVD uses the safe rank selector. SBPQ$^{*}$ uses Base Loss $+\,10\times$ Sobolev. A dash with $n/3$ indicates incomplete seed coverage.}"
    yield r"\label{tab:poseidon-compression-three-seeds}"
    yield r"\setlength{\tabcolsep}{3pt}"
    yield r"\resizebox{\textwidth}{!}{%"
    yield r"\begin{tabular}{@{}clrrrrrrrrrrr@{}}"
    yield r"\toprule"
    yield row(["Compression Ratio", "Method", r"\multicolumn{5}{c}{NS-PwC}",
               r"\multicolumn{3}{c}{CE-RM}", r"\multicolumn{3}{c}{Wave-Gauss}"])
    yield r"\cmidrule(lr){3-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}"
    loss_labels = [r"Base Loss $\downarrow$", r"Sobolev $\downarrow$"]
    yield row(["", "", "Size", *loss_labels, r"Div-Free $\downarrow$", r"Vorticity $\downarrow$",
               "Size", *loss_labels, "Size", *loss_labels])
    yield r"\midrule"
    origin = ["$1$", "FP32"]
    for dataset, (_, metrics) in DATASETS.items():
        origin.extend([f"{origin_sizes[dataset] / 1e6:.3f} M"] + [r"$0.00$\%"] * len(metrics))
    yield row(origin)
    for ratio, fraction in RATIOS.items():
        target_bits = int(32 * ratio)
        yield r"\midrule"
        for method in ("awq", "gptq", "brecq", "ppq", "safe-safe", "sbpq", "sbpq10"):
            if method == "safe-safe":
                yield model_row("", "SAFE-SVD", method, ratio)
            else:
                setting = "$" + fraction + "$" if method == "awq" else ""
                yield model_row(setting, QUANT_METHODS[method], method, target_bits)
    yield r"\bottomrule"
    yield r"\end{tabular}%"
    yield r"}"
    yield rf"% Percentage per seed: 100 * abs(compressed - FP) / (abs(FP) + {epsilon:g})."
    yield r"\end{table*}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Write LaTeX here instead of stdout")
    parser.add_argument("--decimals", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=1e-12, help="Stabilizer for the FP denominator")
    args = parser.parse_args()
    if args.decimals < 0 or not math.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error("decimals and epsilon must be nonnegative and epsilon must be finite")
    data = collect(args.root.resolve(), args.epsilon)
    output = "\n".join(latex(*data, args.decimals, args.epsilon)) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
