"""Shared settings for the LT-DETR moose/deer experiments.

Everything that defines an experiment lives here: the survey-date folds,
the class names, the augmentations and the three pretraining configurations
of the ablation study (paper Table 4). The training and evaluation scripts
read from this module, so the paper's settings are defined in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Root of the cross-validation dataset built by scripts/prepare_data.py.
# Override with the LTDETR_DATA_ROOT environment variable or --data-root.
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "5_Fold_CV"
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "experiments"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"


def data_root(override: str | os.PathLike | None = None) -> Path:
    """Return the dataset root: explicit argument > $LTDETR_DATA_ROOT > default."""
    if override is not None:
        return Path(override)
    return Path(os.environ.get("LTDETR_DATA_ROOT", DEFAULT_DATA_ROOT))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# YOLO class ids used in the label files.
CLASS_NAMES = {0: "Moose", 1: "Deer"}

# The five survey-date folds (paper Table 5). Each fold is used once as the
# held-out test set. February 29 only contained moose, so it was merged with
# March 11 to balance the classes across folds.
# key = fold directory name, value = survey-date folders in the Zenodo archive.
FOLDS: dict[str, list[str]] = {
    "Fold_1_Feb29_Mar11": ["feb_29", "mar_11"],
    "Fold_2_Mar01": ["mar_1"],
    "Fold_3_Mar05": ["mar_5"],
    "Fold_4_Mar09": ["mar_9"],
    "Fold_5_Mar10": ["mar_10"],
}
TEST_FOLDS = list(FOLDS)

# Image size and augmentations shared by all configurations.
# Flips plus brightness/contrast jitter; saturation and hue are disabled
# because the imagery is single-channel thermal. lightly-train adds its
# default geometric augmentations (IoU crop, zoom-out, scale jitter).
TRANSFORM_ARGS = {
    "image_size": (640, 640),
    "random_flip": {"horizontal_prob": 0.5, "vertical_prob": 0.5},
    "photometric_distort": {
        "brightness": (0.875, 1.125),
        "contrast": (0.5, 1.5),
        "saturation": (1, 1),
        "hue": (0, 0),
        "prob": 0.5,
    },
}

BATCH_SIZE = 4

# ---------------------------------------------------------------------------
# Pretraining configurations (paper Tables 2 and 4)
# ---------------------------------------------------------------------------
# A: random backbone + random detection head       120k steps, lr 1e-4 / 1e-4
# B: DINOv3 backbone + random detection head        72k steps, lr 1e-6 / 1e-4
# C: DINOv3 -> COCO backbone + COCO detection head  12k steps, lr 1e-6 / 5e-5
#
# The backbone lr of 1e-6 for B and C is lightly-train 0.13.2's default
# `backbone_lr`, which is why it is not set explicitly below.
# Configuration C is the "LT-DETR" model reported in the main results.

# File name of the DINOv3 ConvNeXt-Small backbone in lightly-train's model cache.
DINOV3_BACKBONE_FILE = "dinov3_convnext_small_lvd1689m.pth"

CONFIGS: dict[str, dict] = {
    "A": {
        "description": "Random backbone + random detection head",
        "experiment": "config_A",
        "model": "dinov3/convnext-small-ltdetr",
        "steps": 120_000,
        "val_every_num_steps": 1000,
        "model_args": {
            "backbone_args": {"pretrained": False, "weights": None},
            "optimizer_lr": 1e-4,
            "backbone_lr": 1e-4,
        },
    },
    "B": {
        "description": "DINOv3 backbone + random detection head",
        "experiment": "config_B",
        "model": "dinov3/convnext-small-ltdetr",
        "steps": 72_000,
        "val_every_num_steps": 1000,
        "model_args": {
            # "backbone_weights" is filled in by backbone_weights_path() at
            # run time. Without it lightly-train initialises the backbone
            # randomly (and only logs an error if the file does not exist).
            "optimizer_lr": 1e-4,
        },
        "needs_dinov3_backbone": True,
    },
    "C": {
        "description": "DINOv3 -> COCO backbone + COCO detection head (LT-DETR)",
        "experiment": "config_C",
        "model": "dinov3/convnext-small-ltdetr-coco",
        "steps": 12_000,
        "val_every_num_steps": 500,
        "model_args": {
            "optimizer_lr": 5e-5,
        },
    },
}

# Confidence threshold used for precision / recall / F1 (paper Section 3.2).
# Tuned on Fold 3 in the paper, then kept fixed for all test folds.
CONF_THRESHOLD = 0.65
IOU_THRESHOLD = 0.5
