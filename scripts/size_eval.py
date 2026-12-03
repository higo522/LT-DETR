"""Evaluate detection performance separately for small, medium and large objects.

    python scripts/size_eval.py --config C

Follows paper Section 2.6: each test image is assigned to a COCO size category
(Small < 32², Medium < 96², Large >= 96² px) by its largest ground-truth box,
after rescaling the image to 640 px width. Each model is then evaluated on each
subset. Background images (no ground truth) belong to no category and are
left out. AP50 per size category is what the paper reports (Table 8).
"""

import argparse
import csv
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ltdetr import config  # noqa: E402
from ltdetr.cli import add_experiment_args, experiment_dir  # noqa: E402
from ltdetr.evaluation import (  # noqa: E402
    SIZE_BINS,
    cached_predictions,
    confusion_matrix,
    image_size_category,
    map_by_class_id,
    prf_from_confusion,
    runs_for_fold,
    split_name,
)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_experiment_args(p)
    p.add_argument("--conf", type=float, default=config.CONF_THRESHOLD)
    p.add_argument("--out", default=None, help="CSV path (default results/size_<experiment>.csv)")
    args = p.parse_args()

    exp_dir = experiment_dir(args)
    root = config.data_root(args.data_root)
    out = Path(args.out) if args.out else config.DEFAULT_RESULTS_DIR / f"size_{exp_dir.name}.csv"

    rows = []
    for i, test_fold in enumerate(config.TEST_FOLDS, start=1):
        categories = None
        for model_idx, run_dir in enumerate(runs_for_fold(exp_dir, test_fold), start=1):
            paths, targets, predictions = cached_predictions(run_dir, root, test_fold, use_cache=not args.no_cache)
            if categories is None:  # same test images for all models of a fold
                categories = [image_size_category(pth, t) for pth, t in zip(paths, targets)]
            for size in SIZE_BINS:
                idx = [k for k, c in enumerate(categories) if c == size]
                if not idx:
                    continue
                t_sub = [targets[k] for k in idx]
                p_sub = [predictions[k] for k in idx]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # nanmean of an all-NaN pair
                    maps = map_by_class_id(p_sub, t_sub)
                prf = prf_from_confusion(confusion_matrix(p_sub, t_sub, conf_threshold=args.conf))
                for c in "MDA":
                    rows.append([f"Test {i}", f"Val {model_idx}", split_name(run_dir), size, c, len(idx),
                                 f"{prf[c]['Precision']:.4f}", f"{prf[c]['Recall']:.4f}", f"{prf[c]['F1']:.4f}",
                                 f"{maps[c]['mAP50']:.3f}", f"{maps[c]['mAP50:95']:.3f}", int(prf[c]["GT"])])
                print(f"Test {i} Val {model_idx} {size:6s} n={len(idx):4d}  "
                      f"AP50 M={maps['M']['mAP50']:.3f} D={maps['D']['mAP50']:.3f} A={maps['A']['mAP50']:.3f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Test Fold", "Val Model", "Split", "Size", "Class", "Images",
                         "Precision", "Recall", "F1", "mAP50", "mAP50:95", "GT"])
        writer.writerows(rows)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
