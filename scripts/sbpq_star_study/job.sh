#!/bin/bash
set -eo pipefail
cd /lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized
source "$HOME/miniconda3/bin/activate" quant
campaign="$PWD/logs/sbpq-star-mechanisms-20261213-v1"
family=${1:?}
action=${2:?}
export PYTHONPATH="$campaign/study:$campaign/$family/code:$campaign/$family/code/scripts"
export OMP_NUM_THREADS=2
unset SBPQ_FP_PDE_SCALE
export SBPQ_GRADIENT_PROBE_STEPS=1,2,3,4,5,9,32,64,200,800,2000,3200
if [[ "$family" == mpp ]]; then
    export PYTHONPATH="$PYTHONPATH:$PWD/logs/mpp-3bit-seed42-v1/deps:$PWD"
    export OMP_NUM_THREADS=4
fi
if [[ "$action" == report ]]; then
    exec python -P -B -u "$campaign/study/report.py"
elif [[ "$action" == smoke ]]; then
    exec python -P -B -u "$campaign/study/worker.py" smoke "$family"
fi
exec python -P -B -u "$campaign/study/worker.py" run "${SLURM_ARRAY_TASK_ID:?}"
