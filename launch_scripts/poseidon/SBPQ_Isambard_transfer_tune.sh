#!/bin/bash
set -eo pipefail
cd /lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized
source "$HOME/miniconda3/bin/activate" quant
campaign="$PWD/logs/sbpq-transfer-tune-20261213-v1"
if [[ "${SBPQ_TUNE_PDE_ARM:-0}" == 1 ]]; then
    campaign="$campaign/pde"
    export SBPQ_FP_PDE_SCALE=1
fi
model=${1:?model}
action=${2:-run}
export PYTHONPATH="$campaign/$model/code"
export OMP_NUM_THREADS=2
export SBPQ_GRADIENT_PROBE_STEPS=1,2,3,4,5,9,32,64,200,800,2000,4000
if [[ "$model" == mpp ]]; then
    export PYTHONPATH="$PYTHONPATH:$PWD/logs/mpp-3bit-seed42-v1/deps:$PWD"
    export OMP_NUM_THREADS=4
fi
if [[ "$action" == prepare ]]; then
    exec python -P -B -u "$campaign/driver.py" prepare "$model"
fi
exec python -P -B -u "$campaign/driver.py" run "$model" "${SLURM_ARRAY_TASK_ID:?}"
