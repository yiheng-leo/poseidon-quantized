#!/bin/bash
#SBATCH --job-name=Poseidon_eval_tuning
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --array=0-2%3
#SBATCH --time=12:00:00
#SBATCH --output=logs/Poseidon-eval-tuning-%A_%a.out

set -eo pipefail
source "$HOME/miniconda3/bin/activate" quant
cd "${PROJECTDIR:?}/ritchie_workspace/poseidon-quantized"
exec python -u -m scripts.isambard_poseidon_tuning "$1" evaluate "$2" "${SLURM_ARRAY_TASK_ID:?}"
