#!/bin/bash
# Train one pretraining configuration on all 20 cross-validation splits as a
# SLURM job array (one split per array task).
#
#   mkdir -p logs                    # SLURM needs the log folder before the job starts
#   sbatch --export=ALL,CONFIG=C slurm/train.sbatch
#   sbatch --export=ALL,CONFIG=A --time=24:00:00 slurm/train.sbatch
#
# Rough wall times per run on one A100: C (12k steps) < 2 h, B (72k) ~ 8-12 h,
# A (120k) ~ 12-24 h. Set --time accordingly.
#
# Edit the account and the environment setup for your cluster. The lines below
# were used on the Digital Research Alliance of Canada's Narval cluster.
#SBATCH --account=def-YOURPI
#SBATCH --job-name=ltdetr_train
#SBATCH --array=0-19                 # 5 test folds x 4 inner splits
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out

module load StdEnv/2023 python/3.11 opencv gcc arrow/25.0.0
source "${VENV:-$PWD/.venv}/bin/activate"
set -euo pipefail  # after module/venv setup, which may use unset variables
: "${CONFIG:?set CONFIG=A, B or C, e.g. sbatch --export=ALL,CONFIG=C slurm/train.sbatch}"

# Compute nodes on many clusters have no internet access:
# * log to Weights & Biases offline and run `wandb sync` from a login node later;
# * pre-fill the model cache from a login node, e.g.
#     export LIGHTLY_TRAIN_MODEL_CACHE_DIR=$PWD/model_cache
#     python -c "from ltdetr.training import backbone_weights_path; backbone_weights_path()"   # config B
#     python -c "from lightly_train._task_models.task_model_helpers import download_checkpoint as d; d('dinov3/convnext-small-ltdetr-coco')"   # config C
export WANDB_MODE=offline
export WANDB_DIR=${WANDB_DIR:-$PWD/wandb}
export WANDB__SERVICE_WAIT=300
export LIGHTLY_TRAIN_DATALOADER_TIMEOUT_SEC=600
export LIGHTLY_TRAIN_MODEL_CACHE_DIR=${LIGHTLY_TRAIN_MODEL_CACHE_DIR:-$PWD/model_cache}
export LTDETR_DATA_ROOT=${LTDETR_DATA_ROOT:-$PWD/data/5_Fold_CV}
mkdir -p logs "$WANDB_DIR" "$LIGHTLY_TRAIN_MODEL_CACHE_DIR"

# Stagger start-up so 20 tasks don't hit the file system / wandb at once.
sleep $((SLURM_ARRAY_TASK_ID * 10))

python scripts/train.py --config "$CONFIG" --task-id "$SLURM_ARRAY_TASK_ID"
