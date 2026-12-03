"""Train LT-DETR on the cross-survey splits for one pretraining configuration.

    python scripts/train.py --config C --all          # all 20 runs, one after another
    python scripts/train.py --config C --task-id 7    # a single run (index 0-19)
    python scripts/train.py --config C --list         # show the run index table

Configurations (paper Tables 2 and 4):
    A  random backbone + random head          120,000 steps
    B  DINOv3 backbone + random head           72,000 steps
    C  DINOv3->COCO backbone + COCO head       12,000 steps  (the main LT-DETR model)

Runs are written to experiments/config_<X>/<split>/ and logged to Weights &
Biases (use --no-wandb to disable, or WANDB_MODE=offline on clusters).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ltdetr import config  # noqa: E402
from ltdetr.data import get_all_splits  # noqa: E402
from ltdetr.training import train  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, choices=sorted(config.CONFIGS))
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--task-id", type=int, help="index of the split to train (0-19), e.g. $SLURM_ARRAY_TASK_ID")
    which.add_argument("--all", action="store_true", help="train all 20 splits sequentially")
    which.add_argument("--list", action="store_true", help="print the split index table and exit")
    p.add_argument("--data-root", default=None, help="default: $LTDETR_DATA_ROOT or data/5_Fold_CV")
    p.add_argument("--experiments-dir", default=str(config.DEFAULT_EXPERIMENTS_DIR))
    p.add_argument("--no-wandb", action="store_true", help="do not log to Weights & Biases")
    args = p.parse_args()

    splits = get_all_splits(config.data_root(args.data_root))
    if args.list:
        for i, s in enumerate(splits):
            print(f"{i:2d}  {s.run_name}")
        return

    if not args.all and not 0 <= args.task_id < len(splits):
        p.error(f"--task-id must be between 0 and {len(splits) - 1} (found {len(splits)} splits in the data root)")
    selected = splits if args.all else [splits[args.task_id]]
    cfg = config.CONFIGS[args.config]
    for split in selected:
        print(f"\n=== Config {args.config} ({cfg['description']}, {cfg['steps']} steps): {split.run_name}")
        out = train(args.config, split, args.experiments_dir, use_wandb=not args.no_wandb)
        print(f"Saved run to {out}")


if __name__ == "__main__":
    main()
