#!/bin/bash
#SBATCH --job-name=Poseidon_SBPQ_prior
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/Poseidon-SBPQ-prior-%A_%a.out

set -eo pipefail
source "$HOME/miniconda3/bin/activate" quant
cd "${PROJECTDIR:?}/ritchie_workspace/poseidon-quantized"
exec python -u -m scripts.isambard_sbpq_prior_sweep "$1" "$2" "${SLURM_ARRAY_TASK_ID:?}"
