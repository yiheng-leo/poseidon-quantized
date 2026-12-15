#!/bin/bash
#SBATCH --job-name=Poseidon_SBPQ_steps_eval
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/Poseidon-SBPQ-steps400-eval-%j.out

set -eo pipefail
source "$HOME/miniconda3/bin/activate" quant
cd "${PROJECTDIR:?}/ritchie_workspace/poseidon-quantized"
exec python -u -m scripts.isambard_sbpq_steps400 "$1" evaluate
