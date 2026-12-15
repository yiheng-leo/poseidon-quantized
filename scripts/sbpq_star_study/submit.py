"""Register each comparison once, with separate GPU preflights for both models."""
import fcntl
import os
import subprocess
from pathlib import Path

from study import LOG, plan, read, write


def submit(name, model, action, hours, rows=(), parallel=1, dependency=None):
    receipt = LOG / (name + ".job")
    if receipt.exists():
        return receipt.read_text().strip()
    cmd = ["sbatch", "--parsable", "--account=brics.u6abp", "--partition=workq", "--qos=normal",
           "--nodes=1", f"--cpus-per-task={2 if action=='report' else 8}", "--job-name=SM13-"+name,
           f"--time={hours}", f"--output={LOG}/{name}-%A_%a.out"]
    if action != "report":
        cmd.append("--gpus=1")
    if rows:
        cmd.append("--array=" + ",".join(str(r["index"]) for r in rows) + f"%{parallel}")
    if dependency:
        cmd.append("--dependency="+dependency)
    cmd += [str(LOG / "study/job.sh"), model, action]
    job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected sbatch receipt {job}")
    receipt.write_text(job+"\n")
    print("SUBMITTED", name, job, flush=True)
    return job


def main():
    with (LOG / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = plan()
        by_id = {r["index"]: r for r in rows}
        if len(by_id) != len(rows) or len({r["output"] for r in rows}) != len(rows):
            raise ValueError("Repeated run or destination")
        for row in rows:
            if "source" in row:
                path = Path(row["source"])
                if read(path/"run_state.json")["status"] != "completed" or not (path/"quantization_state.pt").is_file():
                    raise ValueError(f"Unready source: {path}")
        manifest = dict(rows=rows, seed42_primary=True, sobolev_coefficient=10,
                        mpp_profile="SafeSVD val/ongt per file 64", vicon_profile="frozen independent valid panel",
                        vicon_training_artifact_extra_profile="original research test, same FP")
        previous = LOG/"plan.json"
        if previous.exists() and read(previous) != manifest:
            raise ValueError("Plan changed after registration")
        write(previous, manifest)
        jobs, lines = [], ["model\tstage\tbits\tseed\tvariant\tjob_id\tresult_path"]
        for family in ("vicon","mpp"):
            items = [r for r in rows if r["model"] == family]
            smoke = submit(family+"-smoke", family, "smoke", "02:00:00")
            pilot = [r for r in items if r["stage"] == "grid" and r["bits"] == 3 and r["variant"] == "replay"]
            replay = submit(family+"-replay", family, "run", "01:30:00", pilot)
            jobs.extend([smoke, replay])
            groups = [
                ("grid", [r for r in items if r["stage"] == "grid" and r not in pilot], 8,
                 "02:30:00", "afterok:"+replay),
                ("restore", [r for r in items if r["stage"] == "restore"], 3,
                 "02:30:00", "afterok:"+replay),
                ("train", [r for r in items if r["stage"] == "train"], 8,
                 "23:55:00", "afterok:"+smoke)]
            identifiers = {pilot[0]["index"]:replay}
            for group, entries, cap, duration, depends in groups:
                if entries:
                    job=submit(family+"-"+group, family, "run", duration, entries, cap, depends)
                    jobs.append(job)
                    identifiers.update({r["index"]:job for r in entries})
            for row in items:
                job = identifiers[row["index"]]+"_"+str(row["index"])
                lines.append("\t".join(map(str,[family,row["stage"],row["bits"],row["seed"],row["variant"],
                                               job,Path(row["output"])/"result.json"])))
        temp=LOG/f".jobs.{os.getpid()}"
        temp.write_text("\n".join(lines)+"\n")
        temp.replace(LOG/"jobs.tsv")
        submit("final-report","vicon","report","00:20:00",dependency="afterany:"+":".join(jobs))


if __name__ == "__main__":
    main()
