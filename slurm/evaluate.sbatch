#!/bin/bash
# Evaluate all runs of one configuration on their test folds.
#
#   mkdir -p logs
#   sbatch --export=ALL,CONFIG=C slurm/evaluate.sbatch
#
#SBATCH --account=def-YOURPI
#SBATCH --job-name=ltdetr_eval
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

module load StdEnv/2023 python/3.11 opencv gcc arrow/25.0.0
source "${VENV:-$PWD/.venv}/bin/activate"
set -euo pipefail  # after module/venv setup, which may use unset variables
: "${CONFIG:?set CONFIG=A, B or C, e.g. sbatch --export=ALL,CONFIG=C slurm/evaluate.sbatch}"
export LTDETR_DATA_ROOT=${LTDETR_DATA_ROOT:-$PWD/data/5_Fold_CV}
mkdir -p logs

python scripts/evaluate.py --config "$CONFIG"
python scripts/conf_sweep.py --config "$CONFIG"
python scripts/size_eval.py --config "$CONFIG"
