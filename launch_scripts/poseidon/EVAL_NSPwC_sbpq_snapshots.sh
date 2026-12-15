#!/bin/bash
#SBATCH --job-name=Poseidon_SBPQ_snapshot_eval
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/Poseidon-SBPQ-snapshot-eval-%j.out

set -eo pipefail
source "$HOME/miniconda3/bin/activate" quant
cd "${PROJECTDIR:?}/ritchie_workspace/poseidon-quantized"
exec python -u -m scripts.isambard_sbpq_bit_snapshots "$1" evaluate
