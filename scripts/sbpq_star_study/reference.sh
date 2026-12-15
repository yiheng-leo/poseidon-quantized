#!/bin/bash
set -eo pipefail
cd /lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized
source "$HOME/miniconda3/bin/activate" quant
campaign="$PWD/logs/sbpq-star-mechanisms-20261213-v1"
export PYTHONPATH="$campaign/study:$campaign/vicon/code"
export OMP_NUM_THREADS=2
exec python -P -B -u "$campaign/study/references.py" "${SLURM_ARRAY_TASK_ID:?}"
