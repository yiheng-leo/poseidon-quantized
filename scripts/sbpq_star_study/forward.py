"""Frozen-panel diagnostics and parameter-budget-matched rounding ablations."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from study import LOG, MFP, OLD, ROOT, metrics, read, vicon_args, write


@lru_cache(maxsize=1)
def panel():
    from quantization.checkpoints import file_sha256
    directory = OLD / "vicon/validation"
    manifest = directory / "samples.json"
    samples = read(manifest)
    identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for entry in samples:
        if file_sha256(directory / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Changed validation samples: {entry['file']}")
    return directory, samples, identity


def vscore(model, cfg):
    from SBPQ.vicon.evaluation import evaluate_model
    directory, samples, identity = panel()
    def batches():
        for row in samples:
            category = row["category"]
            payload = torch.load(directory / row["file"], map_location="cpu", weights_only=True)
            yield category, (category, payload)
    torch.set_float32_matmul_precision("highest")
    result = metrics("vicon", evaluate_model(model,batches,cfg,"cuda"), read(directory / "fp.json")["metrics"])
    return dict(result, profile="frozen-valid-384", sample_sha256=identity)


def native_mpp_score(checkpoint, folder, tag, bits):
    result = folder / f"{tag}.json"
    subprocess.run([sys.executable,"-P","-B","-u",str(Path(__file__).with_name("worker.py")),
                    "eval-mpp",str(checkpoint),str(result),str(bits)],check=True)
    return read(result)


def mscore(model, folder, tag, bits):
    with TemporaryDirectory(prefix="reconstructed-",dir=folder) as scratch:
        file = Path(scratch) / "native_model.pt"
        torch.save(model.native_state(),file)
        return native_mpp_score(file,folder,tag,bits)


def load_fp(row, calibration=False):
    from quantization.common import forward_model
    seed = row["seed"]
    if row["model"] == "vicon":
        from SBPQ.vicon.blocks import build_block_mapping
        from SBPQ.vicon.data_utils import build_calibration_loader, load_config
        from SBPQ.vicon.model_utils import load_model
        args = vicon_args(row["bits"],seed=seed,calibration_seed=seed)
        model = load_model(args,"cuda")
        return model,build_block_mapping(model)[1],load_config(args),build_calibration_loader(args)[0] if calibration else None
    import random
    import numpy as np
    import quantize_mpp
    from quantization.mpp import MPPAdapter
    sys.path.insert(0,str(ROOT/"SafeSVD"))
    from evaluation.mpp.runtime import load_mpp_bundle
    from evaluation.mpp.physics import SOBOLEV_ORDERS
    bundle = load_mpp_bundle(ROOT/"multiple_physics_pretraining",ROOT/"models/MPP/MPP_AViT_L",ROOT/"data/raw_data",
                             "cuda",yaml_config=ROOT/"safe_svd/configs/mpp_avit_L_config.yaml",include_validation=False)
    batches = None
    if calibration:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        batches,selection = quantize_mpp.calibration(bundle,seed,8,SOBOLEV_ORDERS)
        if selection != read(Path(row["source"])/"plan.json")["selection"]:
            raise ValueError("MPP feedback calibration differs from source calibration")
    model=MPPAdapter(bundle.model).eval()
    return model,model.quantization_layers(),None,batches


@torch.inference_mode()
def hessians(model,layers,batches,family):
    from quantization.common import forward_model
    from quantization.poseidon_ptq import _Gram, _sample_rows
    if family=="vicon":
        from SBPQ.vicon.model_utils import model_forward as run_model
    else:
        run_model=forward_model
    collectors={name:_Gram(layer.in_features,"cuda") for name,layer in layers.items()}
    handles=[]
    for name,layer in layers.items():
        def collect(mod,inputs,key=name):
            x=inputs[0].detach().reshape(-1,mod.in_features).float()
            collectors[key].add(_sample_rows(x,512))
        handles.append(layer.register_forward_pre_hook(collect))
    try:
        for batch in batches:
            run_model(model,batch,"cuda")
    finally:
        for hook in handles:
            hook.remove()
    return collectors


def group_steps(weight, row_step, size):
    """Preserve each row's mean log step, weighted by group width."""
    scales, widths = [], []
    for part in weight.float().split(size,dim=1):
        qs=torch.quantile(part,part.new_tensor([.0001,.9999]),dim=1)
        scales.append((qs[1]-qs[0]).clamp_min(1e-12))
        widths.append(part.shape[1])
    spans=torch.stack(scales,dim=1)
    widths=spans.new_tensor(widths)
    geometric=(spans.log()*widths).sum(1)/weight.shape[1]
    return spans * (row_step/geometric.exp())[:,None],widths


def apply_group_grid(weight, scales, size, gram=None):
    if gram is None:
        return torch.cat([(part/scales[:,i,None]).round()*scales[:,i,None]
                          for i,part in enumerate(weight.split(size,dim=1))],dim=1)
    from quantization.gptq import prepare_hessian
    inv,dead,_=prepare_hessian(gram.mean(),.01,False)
    working=weight.float().clone()
    working[:,dead]=0
    out=torch.empty_like(working)
    for start in range(0,working.shape[1],128):
        stop=min(start+128,working.shape[1])
        block=working[:,start:stop]
        errors=torch.empty_like(block)
        for j in range(stop-start):
            col=start+j
            scale=scales[:,col//size]
            value=block[:,j]
            rounded=(value/scale).round()*scale
            out[:,col]=rounded
            error=(value-rounded)/inv[col,col]
            errors[:,j]=error
            block[:,j+1:]-=error[:,None]*inv[col,col+1:stop]
        working[:,stop:]-=errors@inv[start:stop,stop:]
    return out


def steps_of(source):
    state=torch.load(source/"quantization_state.pt",map_location="cpu",weights_only=True)
    return state["steps"]


def gptq_path(bits):
    return ROOT/f"results/VICON/isambard-vicon-baselines-default-v1/gptq/w{bits}a32-default"


def gptq_rate(model,bits):
    if model=="vicon":
        return read(gptq_path(bits)/"evaluation.json")["avg_weight_bits"]
    return read(MFP.with_name("summary.json"))["comparisons"][f"gptq-{bits}bit"]["avg_weight_bits"]


@torch.inference_mode()
def grid(row,source,folder,variant):
    from SBPQ.vicon.ranges import compute_weight_ranges
    from quantization.artifacts import load_quantized_artifact
    mode=variant.removeprefix("original-")
    feedback=mode.startswith("group128-feedback")
    matched_group=mode.startswith("group128") and mode.endswith("-gptq-budget")
    model,layers,cfg,calibration=load_fp(row,calibration=feedback)
    grams=hessians(model,layers,calibration,row["model"]) if feedback else {}
    step=steps_of(source)
    ranges=compute_weight_ranges(layers,.0001)
    if set(layers)!=set(step) or set(layers)!=set(ranges):
        raise ValueError("FP layer names differ from trained scales")
    count=sum(l.weight.numel() for l in layers.values())
    b={k:torch.log2(ranges[k]["weight_ranges"].double()/step[k].double()) for k in layers}
    original=sum(b[k].sum().item()*l.in_features for k,l in layers.items())/count
    saved=read(source/"metadata.json")
    reported=saved.get("quantization",saved)["avg_weight_bits"]
    if not math.isclose(original,reported,abs_tol=1e-4):
        raise ValueError(f"Reconstructed bits {original} versus artifact {reported}")
    noise_draw=mode.startswith("noise-draw-")
    target=original if noise_draw or mode in ("replay","uniform-native") else float(row["bits"])
    if mode=="gptq-budget" or matched_group:
        target=gptq_rate(row["model"],row["bits"])
    if noise_draw:
        seed=41000+int(mode.rsplit("-",1)[1])
        generator=torch.Generator(device="cuda").manual_seed(seed)
    if mode=="protect-io":
        protected={"pre_proj","post_proj"}
        protected_count=sum(layers[k].weight.numel() for k in protected)
        rest_bits=sum(b[k].sum().item()*l.in_features for k,l in layers.items() if k not in protected)
        shift=(target*count-8*protected_count-rest_bits)/(count-protected_count)
    bitsum=0.
    exported_scales={}
    for k,layer in layers.items():
        w=layer.weight
        rng=ranges[k]["weight_ranges"].to(w)
        s=step[k].to(w)
        if mode=="protect-io":
            s=rng/256 if k in protected else s*2.**(-shift)
        elif mode.startswith("uniform"):
            s=rng*2.**(-target)
        elif mode!="replay" and not noise_draw:
            s=s*2.**(original-target)
        if mode.startswith("group128"):
            scales,widths=group_steps(w,s,128)
            bitsum+=(torch.log2(rng[:,None].double()/scales.double())*widths).sum().item()
            w.copy_(apply_group_grid(w,scales,128,grams.pop(k,None)))
            if matched_group:
                exported_scales[k]=scales.cpu()
        else:
            bitsum+=torch.log2(rng.double()/s.double()).sum().item()*layer.in_features
            if noise_draw:
                perturb=torch.rand(w.shape,device=w.device,dtype=w.dtype,generator=generator)-.5
                w.add_(perturb*s[:,None])
            else:
                w.copy_((w/s[:,None]).round()*s[:,None])
    actual=bitsum/count
    if abs(actual-target)>1e-4:
        raise ValueError(f"Actual rate {actual} versus control rate {target}")
    if mode=="replay":
        if row["model"]=="vicon":
            old,_=load_quantized_artifact(source,"cpu")
            matches=all(torch.equal(v.cpu(),old.state_dict()[k]) for k,v in model.state_dict().items())
        else:
            old=torch.load(source/"compressed_model.pt",map_location="cpu",weights_only=True)
            matches=all(torch.equal(v,old[k]) for k,v in model.native_state().items())
        if not matches:
            raise ValueError("Replayed rounding grid differs from saved model")
    if matched_group:
        def save(value,name):
            tmp=folder/f".{name}.{os.getpid()}.tmp"
            torch.save(value,tmp)
            tmp.replace(folder/name)
        save({"weight_scales":exported_scales,"group_size":128,"source":str(source)},"quantization_state.pt")
        if row["model"]=="vicon":
            scored=vscore(model,cfg)
            save(model.cpu(),"compressed_model.pt")
        else:
            save(model.native_state(),"compressed_model.pt")
            scored=native_mpp_score(folder/"compressed_model.pt",folder,"grid-profile",actual)
        write(folder/"metadata.json",dict(model_family=row["model"],quantization=dict(method="sbpq",
              avg_weight_bits=actual,variant=mode,source=str(source),group_size=128,packed_integer_weights=False)))
        if row["model"]=="vicon":
            from worker import vicon_research
            scored["research_test"]=vicon_research(row,folder,folder)
        write(folder/"run_state.json",dict(status="completed"))
    else:
        scored=vscore(model,cfg) if row["model"]=="vicon" else mscore(model,folder,"grid-profile",actual)
    return dict(scored,actual_bits=actual,source_bits=original,source=str(source),
                quantized_parameters=count,feedback_calibration_rows_per_layer_per_batch=512 if feedback else None,
                replay_weight_identity=True if mode=="replay" else None,
                representation="continuous_uniform_noise_proxy" if noise_draw else "materialized_grid",
                noise_seed=seed if noise_draw else None)


@torch.inference_mode()
def restore(row,folder):
    from quantization.artifacts import load_quantized_artifact
    source=Path(row["source"])
    model,_=load_quantized_artifact(source,"cuda")
    fp,layers,cfg,_=load_fp(row)
    original={n:model.get_submodule(n).weight.detach().cpu().clone() for n in layers}
    from SBPQ.vicon.ranges import compute_weight_ranges
    ranges=compute_weight_ranges(layers,.0001)
    steps=steps_of(source)
    result={}
    groups={"untouched":[], "pre":["pre_proj"], "post":["post_proj"], "pre-post":["pre_proj","post_proj"],
            "attention":[n for n in layers if ".self_attn." in n],
            "mlp":[n for n in layers if ".linear1" in n or ".linear2" in n],
            "first-block":[n for n in layers if n.startswith("transformer.layers.0.")],
            "last-block":[n for n in layers if n.startswith("transformer.layers.9.")],
            "all":list(layers)}
    total=sum(l.weight.numel() for l in layers.values())
    for label,names in groups.items():
        if label!="untouched" and not names:
            raise ValueError(f"Empty restoration group {label}")
        for n,layer in layers.items():
            model.get_submodule(n).weight.copy_(layer.weight if n in names else original[n])
        recovered=sum(layers[n].weight.numel() for n in names)
        bit_sum=32*recovered+sum(torch.log2(ranges[n]["weight_ranges"].double()/steps[n].double()).sum().item()
                                 *l.in_features for n,l in layers.items() if n not in names)
        result[label]=dict(vscore(model,cfg),restored_layers=names,restored_fraction=recovered/total,
                           effective_bits_with_fp=bit_sum/total)
        write(folder/f"{label}.json",result[label])
        print("RESTORE",label,result[label]["score"],flush=True)
    previous=read(source/"validation.json")
    for c,ms in result["untouched"]["categories"].items():
        for k in ("base_loss","rel_sobolev"):
            if not math.isclose(ms[k],previous["metrics"][c][k],rel_tol=1e-4,abs_tol=1e-10):
                raise ValueError("Untouched restoration differs from frozen validation")
    gptq,_=load_quantized_artifact(gptq_path(row["bits"]),"cuda")
    result["gptq"]=dict(vscore(gptq,cfg),actual_bits=gptq_rate("vicon",row["bits"]))
    return result
