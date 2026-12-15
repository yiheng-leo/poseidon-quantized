"""Score the four published VICON baseline artifacts on the frozen validation panel."""
import os
from pathlib import Path
import sys

from study import LOG, VREF, read, vicon_args, write


def main(bits):
    from forward import vscore
    from SBPQ.vicon.data_utils import load_config
    from quantization.artifacts import load_quantized_artifact
    rows=read(read(VREF/"plan.json")["baseline_plan"])["rows"]
    cfg=load_config(vicon_args(bits))
    for method in ("gptq","awq","brecq","ppq"):
        row,=[r for r in rows if r["bits"]==bits and r["method"]==method]
        path=Path(row["artifact"])
        profile=read(path/"evaluation.json")
        if read(path/"run_state.json")["status"]!="completed":
            raise ValueError(f"Baseline artifact incomplete: {path}")
        model,_=load_quantized_artifact(path,"cuda")
        score=vscore(model,cfg)
        del model
        out=LOG/"references"/f"vicon-{method}-{bits}.json"
        write(out,dict(score,actual_bits=profile["avg_weight_bits"],source=str(path),
                       job=os.environ["SLURM_ARRAY_JOB_ID"]+"_"+os.environ["SLURM_ARRAY_TASK_ID"]))
        print("VERIFIED",method,bits,score["ratio_to_fp"],flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
