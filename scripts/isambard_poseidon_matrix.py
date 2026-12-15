"""Build and run the 3/4/8-bit Isambard Poseidon experiment matrix."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

from quantization.checkpoints import atomic_json
from quantization.experiments import effective_settings
from quantization.runner import parse_args, validate_args
from scripts.run_ppq_nspwc_bit8_gamma import prune_completed_caches


DATASETS = {
    "NS-PwC": ("fluids.incompressible.PiecewiseConstants", 2, 20),
    "CE-RM": ("fluids.compressible.RichtmyerMeshkov", 1, 20),
    "Wave-Gauss": ("wave.Gaussians", 1, 15),
}
GAMMAS = {3: "2.3656939e-3", 4: "3.3782515e-4", 8: "1.1759174e-7"}
SEEDS = (("default", 1, "n", 42), ("seed7", 7, "y", 7), ("seed42", 42, "y", 42))
MODULES = {"ppq": "PPQ.ppq", "brecq": "BRECQ.brecq", "sbpq": "SBPQ.sbpq"}
DATA = Path("poseidon/camlab-ethz/down_streams")
ROUND = "isambard-3seed-v1"


def read_json(path):
    return json.loads(path.read_text())


def completed(path):
    state = path / "run_state.json"
    return (
        state.is_file()
        and read_json(state)["status"] == "completed"
        and all((path / name).is_file() and (path / name).stat().st_size
                for name in ("metadata.json", "compressed_model.pt"))
    )


def previous_result(dataset, family, bits, label, settings):
    if (dataset, label) != ("NS-PwC", "default"):
        return None
    root = Path("results/NS-PwC")
    if family == "ppq":
        output = root / "ppq-layerwise-traj16-ft10-b32-sweep" / f"gamma-{GAMMAS[bits]}"
    elif family == "brecq" and bits == 8:
        output = root / "brecq-traj16-ft10"
    else:
        return None
    if completed(output):
        saved = read_json(output / "experiment.json")["settings"]
        comparable = dict(settings)
        if family == "ppq":
            # Layerwise PPQ optimizes with gamma. target_bits is a label.
            comparable["target_bits"] = 8.0
        if saved == comparable:
            return str(output)
    return None


def make_plan():
    for short, (dataset, _, _) in DATASETS.items():
        model = Path("models/poseidon", dataset)
        for path in (DATA / f"{short}.nc", model / "config.json", model / "pytorch_model.bin"):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)

    rows = []
    for family, bits, (label, seed, random_calibration, calibration_seed), short in product(
        MODULES, GAMMAS, SEEDS, DATASETS
    ):
        dataset, sobolev_order, _ = DATASETS[short]
        output = Path("results", short, ROUND, f"{family}-traj16-ft10-bit{bits}-{label}")
        flags = {
            "model_path": f"models/poseidon/{dataset}", "dataset": dataset, "data_path": DATA,
            "traj_num": 16, "random_calibration": random_calibration,
            "calibration_seed": calibration_seed, "final_time": 10, "time_back": 0,
            "batch_size": 32, "num_workers": 0, "activation_bits": 32, "seed": seed,
            "DEV": "cuda", "save_path": output,
        }
        if family == "ppq":
            flags.update(config="configs/ppq/layerwise.json", variant="layerwise",
                         target_bits=bits, init_bits=8, mc_samples=10, epochs=5,
                         learning_rate=9.1e-4, eta=1e-6, percentile=1e-4,
                         gamma=GAMMAS[bits], save_every=1000)
        elif family == "brecq":
            flags.update(config="configs/brecq/default.json", weight_bits=bits,
                         rec_batchsize=128, reconstruction_iterations=5000,
                         reconstruction_lr=1e-3, save_every=1000)
        else:
            flags.update(config="configs/sbpq/default.json", target_bits=bits,
                         init_bits=8, mc_samples=10, total_steps=200,
                         likelihood_scale=0.0625, sobolev_order=sobolev_order,
                         learning_rate=3.75e-5, save_every=100)
        argv = [token for key, value in flags.items() for token in (f"--{key}", str(value))]
        _, parsed = parse_args(argv, default_method=family, family=family)
        validate_args(parsed)
        settings = effective_settings(parsed)
        reused = previous_result(short, family, bits, label, settings)
        rows.append({
            "dataset": short, "method": family, "bits": bits, "seed_group": label,
            "output": reused or str(output), "reused": reused is not None,
            "argv": argv, "settings": settings,
        })
    return rows


def quantize(rows, family, index):
    jobs = [row for row in rows if row["method"] == family and not row["reused"]]
    row = jobs[index]
    output = Path(row["output"])
    command = [sys.executable, "-u", "-m", MODULES[family], *row["argv"]]
    manifest = output / "experiment.json"
    if manifest.is_file():
        if read_json(manifest)["settings"] != row["settings"]:
            raise ValueError(f"Settings differ for {output}")
        if completed(output):
            print(f"Already completed: {output}", flush=True)
            return
        command.extend(("--resume", str(output)))
    print(f"Quantizing {output}", flush=True)
    if family != "ppq":
        subprocess.run(command, check=True)
    else:
        with subprocess.Popen(command) as child:
            while True:
                try:
                    status = child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        prune_completed_caches(output, row["settings"]["epochs"])
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        print(f"PPQ cache cleanup: {error}", file=sys.stderr, flush=True)
                else:
                    if status:
                        raise subprocess.CalledProcessError(status, command)
                    break
    if not completed(output):
        raise RuntimeError(f"Missing completed model: {output}")


def evaluate(rows, short):
    dataset, _, final_time = DATASETS[short]
    paths = [Path(row["output"]) for row in rows if row["dataset"] == short]
    available = [str(path) for path in paths if completed(path)]
    for path in paths:
        if str(path) not in available:
            print(f"Skipping incomplete quantization: {path}", flush=True)
    if not available:
        raise RuntimeError(f"No completed artifacts for {short}")
    subprocess.run([
        sys.executable, "-u", "-m", "evaluation.evaluate", "--models", *available,
        "--checkpoint", f"models/poseidon/{dataset}", "--dataset", dataset,
        "--data_path", str(DATA), "--protocol", "safe-svd", "--split", "test",
        "--eval_obj", "ongt", "--final_time", str(final_time), "--DEV", "cuda",
        "--batch_size", "256", "--physics_batch_size", "10", "--num_workers", "0",
        "--output_path", f"results/{short}/result.json",
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    train = commands.add_parser("quantize")
    train.add_argument("method", choices=MODULES)
    train.add_argument("index", type=int)
    test = commands.add_parser("evaluate")
    test.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    if args.command == "plan":
        if args.manifest.exists():
            raise FileExistsError(args.manifest)
        rows = make_plan()
        atomic_json(rows, args.manifest)
        for family in MODULES:
            pending = sum(row["method"] == family and not row["reused"] for row in rows)
            print(f"{family} {pending}")
    elif args.command == "quantize":
        quantize(read_json(args.manifest), args.method, args.index)
    else:
        evaluate(read_json(args.manifest), args.dataset)


if __name__ == "__main__":
    main()
