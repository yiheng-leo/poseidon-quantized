#!/bin/bash
set -eo pipefail
cd /lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized
source "$HOME/miniconda3/bin/activate" quant
campaign="$PWD/logs/sbpq-star-mechanisms-20261213-v1"
family=${1:?}
export PYTHONPATH="$campaign/study:$campaign/$family/code:$campaign/$family/code/scripts"
export OMP_NUM_THREADS=2
if [[ "$family" == "mpp" ]]; then
    export PYTHONPATH="$PYTHONPATH:$PWD/logs/mpp-3bit-seed42-v1/deps:$PWD"
    export OMP_NUM_THREADS=4
fi
exec python -P -B -u "$campaign/study/followup.py" "${SLURM_ARRAY_TASK_ID:?}"
