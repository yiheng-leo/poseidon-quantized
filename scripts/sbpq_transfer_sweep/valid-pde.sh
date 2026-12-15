#!/bin/bash
set -eo pipefail
cd /lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized
source "$HOME/miniconda3/bin/activate" quant
d="$PWD/logs/sbpq-transfer-tune-20261213-v1"
export PYTHONPATH="$d:$d/vicon/code" OMP_NUM_THREADS=2
if [[ "$1" == validate-pde ]]; then
 exec python -P -B -u "$d/validate_report.py" validate-pde "$SLURM_ARRAY_TASK_ID"
fi
exec python -P -B -u "$d/validate_report.py" "$1"
