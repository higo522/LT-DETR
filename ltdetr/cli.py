"""Command-line helpers shared by the evaluation scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

from ltdetr import config


def add_experiment_args(p: argparse.ArgumentParser) -> None:
    """--config / --experiment-dir, --data-root and --no-cache."""
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--config", choices=sorted(config.CONFIGS))
    which.add_argument("--experiment-dir", help="folder holding the 20 run directories")
    p.add_argument("--data-root", default=None, help="default: $LTDETR_DATA_ROOT or data/5_Fold_CV")
    p.add_argument("--no-cache", action="store_true",
                   help="recompute predictions instead of reusing <run>/test_predictions.pkl")


def experiment_dir(args: argparse.Namespace) -> Path:
    if args.experiment_dir:
        return Path(args.experiment_dir)
    return config.DEFAULT_EXPERIMENTS_DIR / config.CONFIGS[args.config]["experiment"]
