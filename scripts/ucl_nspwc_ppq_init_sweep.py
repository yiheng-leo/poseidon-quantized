"""Run paired NS-PwC PPQ gamma sweeps in UCL GPU tmux sessions."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import time

from scripts import poseidon_experiment_queue as queue


ROUND = "ppq-init-target-v1"
INITIAL_GAMMAS = {
    2: ("1e-2", "1e-3"),
    3: ("2.3656939e-3", "7.5e-4"),
    4: ("3.3782515e-4", "1e-4"),
}
MAX_ADDITIONAL = 5


def make_job(root, target, init_bits, gamma):
    gamma = format(float(gamma), ".8g")
    job = queue.make_job(root, "NS-PwC", "ppq-layerwise", target, 1, gamma=gamma, tuning=True)
    name = f"bit{target}-init{init_bits}-gamma-{gamma}"
    run_dir = Path(job["run_dir"]).parent / ROUND / name
    log = Path(job["log"]).parent / ROUND / f"{name}.log"
    job.update(id=name, run_dir=str(run_dir), log=str(log))
    job["expected"].update(init_bits=init_bits, batch_size=32)
    for flag, value in (("--init_bits", init_bits), ("--batch_size", 32), ("--save_path", run_dir)):
        job["quantize"][job["quantize"].index(flag) + 1] = str(value)
    return job


def initialize(directory, root):
    from quantization.runner import parse_args, validate_args

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "initialize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan_path = directory / "plan.json"
        if plan_path.exists():
            raise FileExistsError(plan_path)
        jobs = [
            make_job(root, target, init, gamma)
            for target, gammas in INITIAL_GAMMAS.items()
            for init in (target, 8)
            for gamma in gammas
        ]
        for job in jobs:
            if Path(job["run_dir"]).exists():
                raise FileExistsError(job["run_dir"])
            flags = job["expected"]
            for path in (Path(flags["model_path"]) / "config.json",
                         Path(flags["model_path"]) / "pytorch_model.bin",
                         Path(flags["data_path"]) / "NS-PwC.nc"):
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
            _, args = parse_args(job["quantize"][4:], default_method="ppq", family="ppq")
            queue.verify_settings(job, vars(validate_args(args)))
        plan = {
            "root": str(root), "source_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "source_sha256": queue.code_hashes(root),
            "script_sha256": queue.digest(__file__),
            "created_at_utc": queue.utc(), "maximum_idle_gpu_memory_mib": 1000,
            "poll_seconds": 30, "minimum_gpu_memory_mib": 14000,
            "initial_gammas": INITIAL_GAMMAS, "max_additional": MAX_ADDITIONAL,
            "initial_jobs": [job for job in jobs if job["expected"]["init_bits"] != 8],
        }
        queue.atomic_json(plan_path, plan)
        print(f"Validated {len(jobs)} PPQ command variants. Plan: {plan_path}", flush=True)


def worker(directory, target, uuid, session):
    plan = queue.read_json(directory / "plan.json")
    root = Path(plan["root"])
    owner = {"host": socket.gethostname(), "gpu_uuid": uuid, "tmux_session": session,
             "worker_pid": os.getpid()}
    status_path = directory / f"worker-bit{target}.json"
    result_path = directory / f"comparison-bit{target}.json"
    lock_dir = root / "logs/poseidon/queues/sbpq-led-v2-20261119/gpu_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    def heartbeat(**status):
        queue.atomic_json(status_path, {**owner, "target_bits": target,
                                       "checked_at_utc": queue.utc(), **status})

    def run_point(init_bits, gamma):
        job = make_job(root, target, init_bits, gamma)
        artifact = queue.completed_artifact(job)
        if artifact is None:
            changes = queue.source_changes(plan)
            if changes or queue.digest(__file__) != plan["script_sha256"]:
                raise RuntimeError(f"Experiment source changed: {changes or [__file__]}")
            while True:
                gpu = queue.gpu_inventory(uuid)
                if gpu["total_mib"] < plan["minimum_gpu_memory_mib"]:
                    raise RuntimeError(f"Insufficient GPU memory: {gpu}")
                compute = subprocess.check_output(
                    ["nvidia-smi", f"--id={uuid}", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True, timeout=20).strip()
                if gpu["used_mib"] < plan["maximum_idle_gpu_memory_mib"] and not compute:
                    break
                heartbeat(status="waiting_gpu", gpu=gpu, job_id=job["id"])
                time.sleep(plan["poll_seconds"])
            print(f"{queue.utc()} {job['id']} on {gpu['name']}", flush=True)
            queue.run_job(directory, plan, job, owner, heartbeat)
            artifact = queue.completed_artifact(job)
            if artifact is None:
                raise RuntimeError(f"Candidate failed; see {job['log']}")
        return {**artifact, "gamma": float(gamma), "init_bits": init_bits,
                "run_dir": job["run_dir"], "log": job["log"]}

    with (directory / f"bit{target}.lock").open("a") as group_lock, (lock_dir / f"{uuid}.lock").open("a") as gpu_lock:
        fcntl.flock(group_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            heartbeat(status="starting")
            points = [run_point(target, gamma) for gamma in plan["initial_gammas"][str(target)]]
            decision, selection = queue.next_gamma(points, target)
            for _ in range(plan["max_additional"]):
                if decision != "candidate":
                    break
                points.append(run_point(target, selection))
                decision, selection = queue.next_gamma(points, target)
            matched = decision == "selected"
            chosen = selection if matched else min(points, key=lambda p: abs(p["avg_weight_bits"] - target))
            result = {"target_bits": target, "matched": matched, "points": points,
                      "chosen": chosen, "status": "waiting_control"}
            if not matched:
                result["reason"] = selection if decision == "needs_attention" else "Candidate budget exhausted"
            queue.atomic_json(result_path, result)
            control = run_point(8, chosen["gamma"])
            result.update(status="completed", init8_at_same_gamma=control,
                          delta_bits=chosen["avg_weight_bits"] - control["avg_weight_bits"])
            queue.atomic_json(result_path, result)
            heartbeat(status="completed", comparison=str(result_path))
        except BaseException as error:
            heartbeat(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    run = commands.add_parser("worker")
    run.add_argument("target", type=int, choices=INITIAL_GAMMAS)
    run.add_argument("gpu_uuid")
    run.add_argument("session")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.command == "init":
        initialize(args.directory.resolve(), root)
    else:
        worker(args.directory.resolve(), args.target, args.gpu_uuid, args.session)


if __name__ == "__main__":
    main()
