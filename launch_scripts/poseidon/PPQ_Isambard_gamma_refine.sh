#!/bin/bash
#SBATCH --job-name=Poseidon_PPQ_refine
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --array=0-5%6
#SBATCH --time=12:00:00
#SBATCH --output=logs/Poseidon-PPQ-refine-%A_%a.out

set -eo pipefail
source "$HOME/miniconda3/bin/activate" quant
cd "${PROJECTDIR:?}/ritchie_workspace/poseidon-quantized"
exec python -u -m scripts.isambard_poseidon_tuning "$1" refine "${SLURM_ARRAY_TASK_ID:?}"
