"""Freeze a VICON validation panel, score candidates, and report budget-matched selections."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

from isambard_sbpq_transfer_tune import LOG, ROOT, VICON_REFERENCE, MPP_FP, load_json, write_json

VALID = LOG / "vicon/validation"


def batches():
    import torch
    for entry in load_json(VALID / "samples.json"):
        path = VALID / entry["file"]
        yield entry["category"], (entry["category"], torch.load(path, map_location="cpu", weights_only=True))


def score(model, cfg):
    from SBPQ.vicon.evaluation import evaluate_model
    return evaluate_model(model, batches, cfg, "cuda")


def validation(index, pde=False):
    import torch
    from torch.utils.data import DataLoader
    from SBPQ.vicon.data_utils import load_config
    from SBPQ.vicon.dataset import all_datasets
    from SBPQ.vicon.model_utils import load_model
    from quantization.artifacts import load_quantized_artifact
    from quantization.checkpoints import file_sha256

    plan = load_json((LOG/"pde" if pde else LOG) / "vicon/plan.json")
    old = load_json(VICON_REFERENCE / "plan.json")["rows"]
    argv = old[0]["argv"]
    evaluation = old[0]["eval_argv"]
    params = SimpleNamespace(model_path=argv[argv.index("--model_path")+1],
                             data_path=argv[argv.index("--data_path")+1],
                             config_override=[argv[i+1] for i,k in enumerate(argv) if k == "--config_override"],
                             config_name=evaluation[evaluation.index("--config_name")+1],
                             config_dir=evaluation[evaluation.index("--config_dir")+1], num_workers=0)
    cfg = load_config(params)
    if index is None:
        VALID.mkdir(exist_ok=True)
        entries = []
        occupied = {Path(p).resolve() for split in ("train","test")
                    for dataset in all_datasets(cfg.datasets,0,42,split).values() for p in dataset.dp}
        for category, dataset in all_datasets(cfg.datasets, 0, 42, "valid").items():
            paths = sorted(dataset.dp)
            if not paths:
                raise ValueError(f"Missing validation files for {category}")
            for number, path in enumerate(sorted(random.Random(42).sample(paths, min(8,len(paths))))):
                if Path(path).resolve() in occupied:
                    raise ValueError(f"Validation file overlaps another split: {path}")
                single = copy.deepcopy(dataset)
                single.dp = [path]
                sample = next(iter(DataLoader(single, batch_size=16, shuffle=False, num_workers=0)))[1]
                name = f"{category}-{number}.pt"
                torch.save(sample, VALID / name)
                entries.append(dict(category=category, source=str(path), file=name, count=len(sample[0]),
                                    sha256=file_sha256(VALID/name)))
        write_json(VALID / "samples.json", entries)
        original = load_model(params, "cuda", explicit_attention=False)
        fp = score(original, cfg)
        del original
        write_json(VALID/"fp.json", {"metrics":fp, "checkpoint_sha256":file_sha256(params.model_path)})
        rows = old
    else:
        rows = [plan["rows"][index]]
    identity = hashlib.sha256((VALID/"samples.json").read_bytes()).hexdigest()
    fp = load_json(VALID/"fp.json")["metrics"]
    for row in rows:
        artifact = Path(row["artifact"])
        model, _ = load_quantized_artifact(artifact, device="cuda")
        metrics = score(model, cfg)
        changes = {c:{k:100*(v/fp[c][k]-1) for k,v in ms.items() if fp[c][k]} for c,ms in metrics.items()}
        dest = (VALID / f"reference-{row['method']}-{row['target_bits']}.json"
                if index is None else artifact/"validation.json")
        write_json(dest, dict(metrics=metrics, change_percent=changes, sample_sha256=identity,
                              avg_weight_bits=load_json(artifact/"metadata.json")["quantization"]["avg_weight_bits"]))
        print("VALID_VERIFIED", dest, flush=True)
        del model


def report(stage):
    records, missing, references = [], [], []
    for model in ("vicon","mpp"):
        plans = [LOG/model/"plan.json"]
        if stage == "final" and (LOG/"pde"/model/"plan.json").is_file():
            plans.append(LOG/"pde"/model/"plan.json")
        for row in [row for p in plans for row in load_json(p)["rows"]]:
            if stage == "quick" and row["stage"] != "fast":
                continue
            artifact = Path(row["artifact"])
            result = artifact / "tuning_result.json"
            select = artifact / ("validation.json" if model == "vicon" else "evaluation.json")
            if not result.exists() or not select.exists():
                missing.append({"model":model,"index":row["index"],"path":str(artifact)})
                continue
            evaluated = load_json(result)
            record = scored(model,row["method"],row["target_bits"],row["name"],row["stage"],
                            evaluated["avg_weight_bits"],load_json(select)["change_percent"],str(select),str(result))
            record.update(job=evaluated["job"], evaluation_change_percent=evaluated["change_percent"])
            records.append(record)
    for file in sorted(VALID.glob("reference-*.json")):
        method, bits = file.stem.removeprefix("reference-").rsplit("-",1)
        item = load_json(file)
        references.append(scored("vicon",method,int(bits),"previous", "baseline",item["avg_weight_bits"],
                                 item["change_percent"],str(file)))
    old = load_json(MPP_FP.with_name("summary.json"))
    for bits in (3,4,8):
        entry = old["comparisons"][f"sbpq-{bits}bit"]
        references.append(scored("mpp","sbpq",bits,"previous","baseline",entry["avg_weight_bits"],
                                 entry["change_percent"],str(MPP_FP.with_name("summary.json"))))
    winners = []
    if stage == "final":
        for model in ("vicon","mpp"):
            for method in ("sbpq","sbpq-star"):
                for bits in (3,4,8):
                    pool = [r for r in records+references if (r["model"],r["method"],r["bits"]) == (model,method,bits)
                            and r["stage"]!="fast" and abs(r["actual_bits"]-bits)<=0.1]
                    winner = min(pool,key=lambda r:r["validation_score"]) if pool else None
                    winners.append(dict(model=model,method=method,bits=bits,winner=winner))
    write_json(LOG/f"{stage}-results.json",dict(complete=not missing,expected=len(records)+len(missing),
                evaluated=records,missing=missing,baseline=references,selection=winners))
    print("REPORT",stage,len(records),"missing",len(missing),flush=True)


def scored(model,method,bits,name,stage,actual,changes,path,result=None):
    base = "base_loss" if model=="vicon" else "mse"
    ratios = [1+m[k]/100 for m in changes.values() for k in (base,"rel_sobolev")]
    score_value = math.exp(sum(math.log(max(r,1e-15)) for r in ratios)/len(ratios))
    return dict(model=model,method=method,bits=bits,name=name,stage=stage,actual_bits=actual,
                validation_score=score_value,validation_change_percent=changes,held_out=path,result=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reference","validate","validate-pde","quick","final"))
    parser.add_argument("index",nargs="?",type=int)
    args=parser.parse_args()
    if args.action in ("quick","final"):
        report(args.action)
    else:
        validation(args.index, pde=args.action=="validate-pde")
