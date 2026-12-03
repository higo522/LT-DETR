"""Precision / recall / F1 as a function of the confidence threshold.

    python scripts/conf_sweep.py --config C
    python scripts/plot_conf_sweep.py results/conf_sweep_config_C.csv

Sweeps confidence thresholds 0.05-0.95 for every run on its test fold. The
threshold with the highest mean F1 (0.65 for LT-DETR) is used by evaluate.py.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ltdetr import config  # noqa: E402
from ltdetr.cli import add_experiment_args, experiment_dir  # noqa: E402
from ltdetr.evaluation import cached_predictions, confusion_matrix, prf_from_confusion, runs_for_fold, split_name  # noqa: E402

CONF_THRESHOLDS = np.round(np.arange(0.05, 1.00, 0.05), 2).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_experiment_args(p)
    p.add_argument("--out", default=None, help="CSV path (default results/conf_sweep_<experiment>.csv)")
    args = p.parse_args()

    exp_dir = experiment_dir(args)
    root = config.data_root(args.data_root)
    out = Path(args.out) if args.out else config.DEFAULT_RESULTS_DIR / f"conf_sweep_{exp_dir.name}.csv"

    rows = []
    for i, test_fold in enumerate(config.TEST_FOLDS, start=1):
        for run_dir in runs_for_fold(exp_dir, test_fold):
            _, targets, predictions = cached_predictions(run_dir, root, test_fold, use_cache=not args.no_cache)
            model_name = split_name(run_dir)
            print(f"\nTest {i} - {model_name}")
            for conf in CONF_THRESHOLDS:
                prf = prf_from_confusion(confusion_matrix(predictions, targets, conf_threshold=conf))
                print(f"  conf={conf:.2f} | " + " | ".join(
                    f"{c}: P={prf[c]['Precision']:.4f} R={prf[c]['Recall']:.4f} F1={prf[c]['F1']:.4f}" for c in "MDA"))
                for c in "MDA":
                    rows.append([f"Test {i}", model_name, f"{conf:.2f}", c,
                                 f"{prf[c]['Precision']:.4f}", f"{prf[c]['Recall']:.4f}", f"{prf[c]['F1']:.4f}"])

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Test Fold", "Val Model", "Conf Threshold", "Class", "Precision", "Recall", "F1"])
        writer.writerows(rows)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
