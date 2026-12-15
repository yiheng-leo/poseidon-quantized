"""Test the layer-restoration findings at fixed rate and isolate the native GPTQ rounding rule."""
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from study import CAMPAIGN, LOG, MFP, ROOT, old_row, read, source_name, write


def plan():
    rows=[]
    for model in ("vicon","mpp"):
        for bits in (3,4,8):
            variants=["gptq-grid-nearest"]
            if model=="vicon" and bits<8:
                variants+=["post-plus2","last-plus-half","first-plus-half","mlp-plus-quarter","attention-plus-quarter"]
            for variant in variants:
                out=ROOT/"results"/model.upper()/CAMPAIGN/f"w{bits}"/"s42/followup"/variant
                source=old_row(model,bits,source_name(model,bits))["artifact"]
                rows.append(dict(index=len(rows),model=model,bits=bits,stage="followup",variant=variant,
                                 seed=42,output=str(out),source=source))
    for model in ("vicon","mpp"):
        for bits in (3,4):
            for name in ("group128-target-gptq-budget","group128-feedback-gptq-budget"):
                folder=ROOT/"results"/model.upper()/CAMPAIGN/f"w{bits}"/"s42/followup"/name
                rows.append(dict(index=len(rows),model=model,bits=bits,stage="followup",variant=name,seed=42,
                                 output=str(folder),source=old_row(model,bits,source_name(model,bits))["artifact"]))
    return rows


def submit():
    rows=plan()
    with (LOG/"followup.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        write(LOG/"followup-plan.json",dict(rows=rows))
        lines=["model\tbits\tseed\tvariant\tjob_id\tresult_path"]
        for model,matched in ((m,f) for m in ("vicon","mpp") for f in (False,True)):
            items=[r for r in rows if r["model"]==model and r["variant"].endswith("-gptq-budget")==matched]
            suffix="matched-fb" if matched else "followup"
            receipt=LOG/(model+"-"+suffix+".job")
            if not receipt.exists():
                ids=",".join(str(r["index"]) for r in items)
                command=["sbatch","--parsable","--account=brics.u6abp","--partition=workq","--qos=normal",
                         "--nodes=1","--gpus=1","--cpus-per-task=8","--time=02:00:00","--array="+ids+"%6",
                         "--job-name=SM13-"+model+"-"+suffix,f"--output={LOG}/{model}-{suffix}-%A_%a.out",
                         str(LOG/"study/followup.sh"),model]
                job=subprocess.check_output(command,text=True).strip().split(";")[0]
                if not job.isdigit():
                    raise ValueError(job)
                receipt.write_text(job+"\n")
            job=receipt.read_text().strip()
            for r in items:
                lines.append("\t".join(map(str,[model,r["bits"],42,r["variant"],job+"_"+str(r["index"]),
                                                Path(r["output"])/"result.json"])))
            print(model,job,len(items),flush=True)
        (LOG/"followup-jobs.tsv").write_text("\n".join(lines)+"\n")


def evaluate(row, folder):
    import torch
    from forward import gptq_path, gptq_rate, grid, load_fp, mscore, steps_of, vscore
    from SBPQ.vicon.ranges import compute_weight_ranges
    from quantization.grouped_weights import effective_bit_sum, quantize_on_grid
    from quantization.artifacts import load_quantized_artifact
    family,bits,variant=row["model"],row["bits"],row["variant"]
    if variant.endswith("-gptq-budget"):
        return grid(row,Path(row["source"]),folder,variant)
    with torch.inference_mode():
        model,layers,cfg,_=load_fp(row)
        count=sum(layer.weight.numel() for layer in layers.values())
        bit_sum=0.
        details={}
        if variant=="gptq-grid-nearest":
            folder0=(gptq_path(bits) if family=="vicon" else
                     Path(read(MFP.with_name("summary.json"))["comparisons"][f"gptq-{bits}bit"]["checkpoint"]).parent)
            state=torch.load(folder0/"quantization_state.pt",map_location="cpu",weights_only=True)
            if set(state)!=set(layers):
                raise ValueError("Native GPTQ and SBPQ target different layers")
            if family=="vicon":
                archive,_=load_quantized_artifact(folder0,"cpu")
            else:
                archive=torch.load(folder0/"compressed_model.pt",map_location="cpu",weights_only=True)
            different,zero_columns=0,0
            for name,layer in layers.items():
                w=layer.weight
                if family=="vicon":
                    saved=archive.get_submodule(name).weight.to(w)
                else:
                    key=(name+".weight").removeprefix("avit.").replace(".core.",".").replace(".projection.",".")
                    saved=archive[key].reshape_as(w).to(w)
                scales=state[name]["weight_scale"].to(w)
                zero=state[name]["zero_point"].to(w)
                bit_sum+=float(effective_bit_sum(w,scales,128,.0001))
                silent=saved.eq(0).all(dim=0)
                zero_columns+=int(silent.sum())
                for idx,part in enumerate(w.split(128,dim=1)):
                    scale,zp=scales[:,idx,None],zero[:,idx,None]
                    orig=saved[:,idx*128:idx*128+part.shape[1]]
                    if not torch.equal(quantize_on_grid(orig,scale,zp,bits),orig):
                        raise ValueError(f"Archived weights are off the recorded grid in {name}")
                    part.copy_(quantize_on_grid(part,scale,zp,bits))
                w[:,silent]=0
                different+=int(torch.count_nonzero(w!=saved))
            target=gptq_rate(family,bits)
            details.update(gptq_source=str(folder0),archive_zero_columns_preserved=zero_columns,
                           fraction_weights_changed_vs_gptq=different/count)
        else:
            step=steps_of(Path(row["source"]))
            ranges=compute_weight_ranges(layers,.0001)
            if variant=="post-plus2":
                selected={"post_proj"}
                extra=2.
            elif variant in ("last-plus-half","first-plus-half"):
                block=9 if variant.startswith("last") else 0
                selected={k for k in layers if k.startswith(f"transformer.layers.{block}.")}
                extra=.5
            else:
                selected={k for k in layers if (".self_attn." in k if variant.startswith("attention")
                                                 else ".linear1" in k or ".linear2" in k)}
                extra=.25
            protected=sum(layers[k].weight.numel() for k in selected)
            if not 0<protected<count:
                raise ValueError("Empty layer selection")
            old=sum(torch.log2(ranges[k]["weight_ranges"].double()/step[k].double()).sum().item()*v.in_features
                    for k,v in layers.items())/count
            target=float(bits)
            for k,layer in layers.items():
                offset=extra if k in selected else -extra*protected/(count-protected)
                scale=step[k].to(layer.weight)*2.**(old-target-offset)
                rng=ranges[k]["weight_ranges"].to(scale)
                bit_sum+=torch.log2(rng.double()/scale.double()).sum().item()*layer.in_features
                layer.weight.copy_((layer.weight/scale[:,None]).round()*scale[:,None])
            details.update(protected_fraction=protected/count,selected_layers=sorted(selected),
                           bits_added_per_selected_row=extra,source_rate=old)
        actual=bit_sum/count
        if not math.isclose(actual,target,abs_tol=1e-4):
            raise ValueError(f"Rate mismatch: {actual}, {target}")
        scored=vscore(model,cfg) if family=="vicon" else mscore(model,folder,"gptq-nearest",actual)
        return dict(scored,actual_bits=actual,**details)


def run(index):
    row=read(LOG/"followup-plan.json")["rows"][index]
    folder=Path(row["output"])
    folder.mkdir(parents=True,exist_ok=True)
    job=os.environ["SLURM_ARRAY_JOB_ID"]+"_"+os.environ["SLURM_ARRAY_TASK_ID"]
    start=time.monotonic()
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/"result.json").exists():
            return
        write(folder/"status.json",dict(state="running",job=job,row=row))
        try:
            scored=evaluate(row,folder)
            write(folder/"result.json",dict(job=job,row=row,result=scored,wall_seconds=time.monotonic()-start))
            write(folder/"status.json",dict(state="completed",job=job,row=row))
            print("VERIFIED",job,folder,scored["ratio_to_fp"],flush=True)
        except Exception:
            write(folder/"status.json",dict(state="failed",job=job,error=traceback.format_exc()))
            raise


if __name__=="__main__":
    if sys.argv[1]=="submit":
        submit()
    else:
        run(int(sys.argv[1]))
