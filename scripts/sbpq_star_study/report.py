"""Collate verified profiles, matched controls and achieved bit rates without GPU use."""
from pathlib import Path
from collections import Counter

from study import LOG, MFP, metrics, read, write


def main():
    rows=read(LOG/"plan.json")["rows"]
    initial_count=len(rows)
    if (LOG/"followup-plan.json").is_file():
        rows=rows+read(LOG/"followup-plan.json")["rows"]
    data, states, profiles = [], Counter(), {}
    for row in rows:
        directory=Path(row["output"])
        state=read(directory/"status.json")["state"] if (directory/"status.json").is_file() else "awaiting"
        if (directory/"result.json").is_file():
            receipt=read(directory/"result.json")
            if receipt["row"] != row:
                raise ValueError(f"Result does not match plan {directory}")
            result=receipt["result"]
            state="completed"
            summaries={}
            by_profile=({"validation":result} if row["stage"] in ("grid","followup") else result
                        if row["stage"]=="restore" else {k:v for k,v in result.items() if k!="artifact"})
            for key,value in by_profile.items():
                summaries[key]={"bits":value.get("actual_bits",value.get("effective_bits_with_fp")),
                                "fp_change_pct":{m:100*(v-1) for m,v in value["ratio_to_fp"].items()},
                                "category_change_pct":value["change_percent"]}
                profiles[(row["model"],row["stage"],row["bits"],row["seed"],row["variant"],key)]=value
            data.append(dict(index=row["index"], model=row["model"], stage=row["stage"],bits=row["bits"],
                             seed=row["seed"],variant=row["variant"],job=receipt["job"],result=str(directory/"result.json"),
                             profiles=summaries))
        states[row["model"]+"-"+row["stage"]+"/"+state]+=1
    pairs=[]
    for key,val in profiles.items():
        family,stage,bits,seed,variant,profile=key
        if stage=="train":
            control="control"
        elif stage=="grid":
            control=({"group128-feedback":"group128-target","uniform-target":"learned-target",
                      "group128-target":"learned-target","protect-io":"learned-target",
                      "original-uniform-native":"original-replay"}.get(variant,"replay"))
        elif stage=="followup":
            if variant=="gptq-grid-nearest":
                continue
            if variant=="group128-feedback-gptq-budget":
                control="group128-target-gptq-budget"
            else:
                control="gptq-budget" if variant.endswith("-gptq-budget") else "learned-target"
        else:
            control="untouched"
        cross_stage=stage=="followup" and control!="group128-target-gptq-budget"
        ref=profiles.get((family,"grid" if cross_stage else stage,bits,seed,control,profile) if stage!="restore"
                         else (family,stage,bits,seed,variant,control))
        if ref is None or val is ref:
            continue
        pairs.append(dict(model=family,stage=stage,bits=bits,seed=seed,variant=variant,profile=profile,control=control,
                          percent_vs_control={k:100*(v/ref["ratio_to_fp"][k]-1) for k,v in val["ratio_to_fp"].items()}))
    benchmarks={}
    official=read(MFP.with_name("summary.json"))
    for bits in (3,4,8):
        for method in ("awq","gptq","brecq","ppq"):
            record=official["comparisons"][f"{method}-{bits}bit"]
            benchmarks[("mpp",bits,method)]=dict(metrics("mpp",record["categories"],official["baseline"]),
                                                  actual_bits=record["avg_weight_bits"],source=str(MFP.with_name("summary.json")))
            file=LOG/"references"/f"vicon-{method}-{bits}.json"
            if file.is_file():
                benchmarks[("vicon",bits,method)]=read(file)
    against_baselines=[]
    for (family,stage,bits,seed,variant,profile),value in profiles.items():
        if stage=="restore" or profile=="research_test" or variant.startswith("noise-draw"):
            continue
        for method in ("awq","gptq","brecq","ppq"):
            ref=benchmarks.get((family,bits,method))
            if ref is None:
                continue
            if value["fp"] != ref["fp"] or (family=="vicon" and value["sample_sha256"] != ref["sample_sha256"]):
                raise ValueError("Cannot compare different baseline panels")
            delta=value["actual_bits"]-ref["actual_bits"]
            against_baselines.append(dict(model=family,stage=stage,bits=bits,seed=seed,variant=variant,
                         profile=profile,baseline=method,actual_bit_difference=delta,within_0_01bit=abs(delta)<=.01,
                         percent_vs_baseline={k:100*(v/ref["ratio_to_fp"][k]-1) for k,v in value["ratio_to_fp"].items()}))
    write(LOG/"summary.json",dict(planned=len(rows),initial_planned=initial_count,followup_planned=len(rows)-initial_count,
                                  completed=len(data),states=dict(states),rows=data,comparisons=pairs,
                                  baselines=[dict(model=k[0],bits=k[1],method=k[2],**v) for k,v in benchmarks.items()],
                                  comparisons_to_baselines=against_baselines))
    print(len(data),"/",len(rows),dict(states))


if __name__=="__main__":
    main()
