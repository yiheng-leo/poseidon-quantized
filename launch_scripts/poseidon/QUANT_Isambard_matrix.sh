#!/bin/bash
#SBATCH --job-name=Poseidon_quant_matrix
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/Poseidon-quant-matrix-%A_%a.out

set -eo pipefail
source "$HOME/miniconda3/bin/activate" quant
cd "${PROJECTDIR:?}/ritchie_workspace/poseidon-quantized"
exec python -u -m scripts.isambard_poseidon_matrix "$1" quantize "$2" "${SLURM_ARRAY_TASK_ID:?}"
