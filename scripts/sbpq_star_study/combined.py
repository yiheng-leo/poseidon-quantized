"""Submit the six seed-42 combined SBPQ* experiments and check their exports."""
import csv
import fcntl
import hashlib
import io
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import traceback

from study import LOG as PREVIOUS, MFP, ROOT, metrics, read, write
from worker import train, validate_artifact


NAME = "sbpq-star-combined-gptq-budget-s42-20261215-v1"
ROUND = ROOT / "logs" / NAME
CODE = ROUND / "code"
EXPORT = "group128-feedback-gptq-budget"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_source(row, path):
    if not (path / "quantization_state.pt").is_file():
        raise FileNotFoundError(path / "quantization_state.pt")
    actual = validate_artifact(row, path)
    settings_file = path / ("experiment.json" if row["model"] == "vicon" else "plan.json")
    settings = read(settings_file)["settings"]
    expected = dict(seed=42, calibration_seed=42, init_bits=row["init"], target_bits=row["bits"],
                    total_steps=800, mc_samples=10, likelihood_scale=row["likelihood_scale"],
                    precision_objective="mc_base_loss")
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"{path}: {key}={settings.get(key)!r}, expected {value!r}")
    return dict(path=str(path), actual_bits=actual, settings_sha256=digest(settings_file),
                steps_sha256=digest(path/"quantization_state.pt"), metadata_sha256=digest(path/"metadata.json"))


def benchmark(model, bits):
    if model == "vicon":
        profile = PREVIOUS / "references" / f"vicon-gptq-{bits}.json"
        ref = read(profile)
        paper = Path(ref["source"]) / "evaluation.json"
        rate = read(paper)["avg_weight_bits"]
        if rate != ref["actual_bits"]:
            raise ValueError(f"GPTQ rates differ between VICON profiles: {bits}")
        return profile, rate, ref
    profile = MFP.with_name("summary.json")
    previous = read(profile)
    entry = previous["comparisons"][f"gptq-{bits}bit"]
    return profile, entry["avg_weight_bits"], metrics("mpp",entry["categories"],previous["baseline"])


def make_plan():
    candidates = read(PREVIOUS/"plan.json")["rows"]
    rows = []
    for model in ("vicon", "mpp"):
        for bits in (3,4,8):
            vicon = model == "vicon"
            row = dict(model=model,bits=bits,seed=42,reference="fp" if vicon else "label",
                       physical=vicon,init=bits if vicon else 8,steps=800,category="all",
                       calibration=256 if vicon else 8,
                       likelihood_scale=(.3 if bits==8 else .03) if vicon else .01)
            sources = [r for r in candidates if r["stage"]=="train" and all(r.get(k)==v for k,v in row.items())]
            if len(sources)>1:
                raise ValueError(f"Ambiguous source for {model} {bits}")
            source, upstream_job = None, None
            if sources:
                origin = Path(sources[0]["output"])
                prior = read(origin/"result.json")
                if prior["row"] != sources[0] or read(origin/"status.json")["state"] != "completed":
                    raise ValueError(f"Unverified source experiment: {origin}")
                artifact = Path(read(origin/"artifact.json")["path"])
                if str(artifact) != prior["result"]["artifact"]:
                    raise ValueError(f"Source pointer changed: {origin}")
                source, upstream_job = check_source(row,artifact), prior["job"]
            ref, rate, _ = benchmark(model,bits)
            folder = ROOT / "results" / model.upper() / NAME / f"w{bits}" / "s42"
            rows.append(dict(row,source=source,source_job=upstream_job,output=str(folder),
                             gptq_rate=rate,gptq_profile=str(ref),gptq_sha256=digest(ref)))
    return dict(rows=rows, variant=EXPORT, sobolev_weight=10, group_size=128,hessian_damping=.01,
                hessian_max_rows_per_batch=512,code_sha256={p.name:digest(p) for p in sorted(CODE.glob("*"))
                                                           if p.is_file()})


def slurm(name, model, bits, walltime, dependencies=()):
    receipt = ROUND / f"{name}.job"
    if receipt.is_file():
        return receipt.read_text().strip()
    cmd = ["sbatch","--parsable","--account=brics.u6abp","--partition=workq","--qos=normal",
           "--nodes=1",f"--time={walltime}","--job-name=C15-"+name,f"--output={ROUND}/{name}-%A_%a.out"]
    if bits:
        cmd += ["--cpus-per-task=8","--gpus=1","--array="+",".join(map(str,bits))]
    else:
        cmd += ["--cpus-per-task=2","--dependency=afterany:"+":".join(dependencies)]
    cmd += [str(CODE/"combined.sh"),model,"run" if bits else "report"]
    job = subprocess.check_output(cmd,text=True).strip().split(";")[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected sbatch receipt: {job}")
    receipt.write_text(job+"\n")
    print("SUBMITTED",name,job,flush=True)
    return job


def submit():
    with (ROUND/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plan = make_plan()
        manifest = ROUND/"plan.json"
        if manifest.is_file() and read(manifest)!=plan:
            raise ValueError("Existing campaign has a different plan")
        write(manifest,plan)
        entries, parents = [], []
        for model in ("vicon","mpp"):
            for fresh in (False,True):
                pool = [r for r in plan["rows"] if r["model"]==model and (r["source"] is None)==fresh]
                if not pool:
                    continue
                name = model+("-train-export" if fresh else "-export")
                parent = slurm(name,model,[r["bits"] for r in pool],
                               ("08:00:00" if model=="vicon" else "12:00:00") if fresh else "01:00:00")
                parents.append(parent)
                for row in pool:
                    job = f"{parent}_{row['bits']}"
                    entries.append([model,row["bits"],42,row["gptq_rate"],"train-and-export" if fresh else "export",
                                    job,row["source_job"] or "",row["output"]+"/result.json",
                                    row["output"]+"/compressed_model.pt"])
                    print("ROW",model,row["bits"],job,row["gptq_rate"],row["output"],flush=True)
        log = io.StringIO()
        writer = csv.writer(log,delimiter="\t",lineterminator="\n")
        writer.writerow(["model","nominal_bits","seed","gptq_effective_bits","action","job_id",
                         "source_job","result_path","model_path"])
        writer.writerows(sorted(entries))
        temp=ROUND/f".jobs.{os.getpid()}"
        temp.write_text(log.getvalue())
        temp.replace(ROUND/"jobs.tsv")
        slurm("report","vicon",[],"00:10:00",parents)


def inspect_result(row, scored, folder):
    ref,rate,gptq = benchmark(row["model"],row["bits"])
    if digest(ref)!=row["gptq_sha256"] or rate!=row["gptq_rate"]:
        raise ValueError("GPTQ reference changed after submission")
    if scored["fp"]!=gptq["fp"] or not math.isclose(scored["actual_bits"],rate,abs_tol=1.e-4,rel_tol=0):
        raise ValueError("Export budget or FP baseline mismatch")
    if row["model"]=="vicon" and scored["sample_sha256"]!=gptq["sample_sha256"]:
        raise ValueError("VICON sample panel differs from GPTQ")
    if read(folder/"run_state.json")["status"]!="completed":
        raise ValueError("Incomplete export")
    for name in ("compressed_model.pt","quantization_state.pt"):
        if (folder/name).stat().st_size==0:
            raise ValueError(f"Empty {name}")
    return {k:100*(v/gptq["ratio_to_fp"][k]-1) for k,v in scored["ratio_to_fp"].items()}


def run(row):
    import torch
    from forward import grid
    folder=Path(row["output"])
    folder.mkdir(parents=True,exist_ok=True)
    job=os.environ["SLURM_ARRAY_JOB_ID"]+"_"+os.environ["SLURM_ARRAY_TASK_ID"]
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/"result.json").exists():
            result=read(folder/"result.json")
            if result["plan"]!=row:
                raise ValueError("Existing output belongs to another plan")
            inspect_result(row,result["evaluation"],folder)
            return
        status=dict(job=job,started_utc=datetime.now(timezone.utc).isoformat(),gpu=torch.cuda.get_device_name())
        try:
            if row["source"] is None:
                write(folder/"status.json",dict(status,phase="train"))
                print("TRAIN",row["model"],row["bits"],flush=True)
                train_dir=folder/"training"
                train_dir.mkdir(exist_ok=True)
                # Match the CUDA defaults of the standalone export jobs.
                subprocess.run([sys.executable,"-P","-B","-u",str(CODE/"combined.py"),"train-source",
                                row["model"],str(row["bits"])],check=True)
                path=Path(read(train_dir/"artifact.json")["path"])
            else:
                path=Path(row["source"]["path"])
            source=check_source(row,path)
            if row["source"] is not None and row["source"]!=source:
                raise ValueError("Learned step sizes or source configuration changed")
            write(folder/"status.json",dict(status,phase="export-and-evaluate",source=str(path)))
            print("EXPORT",row["model"],row["bits"],"GPTQ target",row["gptq_rate"],flush=True)
            scored=grid(dict(row,source=str(path)),path,folder,EXPORT)
            comparison=inspect_result(row,scored,folder)
            meta=read(folder/"metadata.json")
            meta.update(seed=row["seed"],requested_bits=row["bits"],gptq_effective_bits=row["gptq_rate"],
                        training_source=source,training_objective="Base Loss + 10 * Sobolev",
                        sobolev_reference=row["reference"],physical_relative=row["physical"],
                        initialization_bits=row["init"])
            write(folder/"metadata.json",meta)
            write(folder/"result.json",dict(plan=row,job=job,source=source,evaluation=scored,
                                           percent_vs_gptq=comparison))
            write(folder/"status.json",dict(status,phase="completed",finished_utc=datetime.now(timezone.utc).isoformat()))
            print("VERIFIED",scored["actual_bits"],comparison,folder,flush=True)
        except Exception:
            write(folder/"status.json",dict(status,phase="failed",error=traceback.format_exc()))
            raise


def report():
    rows=read(ROUND/"plan.json")["rows"]
    results, pending = [], []
    for row in rows:
        folder=Path(row["output"])
        if not (folder/"result.json").is_file():
            pending.append(dict(model=row["model"],bits=row["bits"],path=str(folder)))
            continue
        result=read(folder/"result.json")
        if result["plan"]!=row:
            raise ValueError(f"Unexpected plan in {folder}")
        scores=result["evaluation"]
        comparison=inspect_result(row,scores,folder)
        results.append(dict(model=row["model"],nominal_bits=row["bits"],seed=42,
                            actual_bits=scores["actual_bits"],gptq_bits=row["gptq_rate"],job=result["job"],
                            fp_change_percent={k:100*(v-1) for k,v in scores["ratio_to_fp"].items()},
                            percent_vs_gptq=comparison,pde_change_percent=scores["change_percent"],
                            research_test=scores.get("research_test"),result_path=str(folder/"result.json")))
    write(ROUND/"summary.json",dict(planned=len(rows),completed=len(results),results=results,pending=pending))
    print("VERIFIED",len(results),"of",len(rows),flush=True)
    if pending:
        raise SystemExit(1)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="submit":
        submit()
    elif action=="report":
        report()
    else:
        model,bits=sys.argv[2],int(sys.argv[3])
        row,=[r for r in read(ROUND/"plan.json")["rows"] if (r["model"],r["bits"])==(model,bits)]
        if action=="run":
            run(row)
        elif action=="train-source":
            train(row,Path(row["output"])/"training",os.environ["SLURM_JOB_ID"])
        else:
            raise ValueError(action)
