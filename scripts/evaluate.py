"""Evaluate all trained runs of a configuration on their held-out test folds.

    python scripts/evaluate.py --config C
    python scripts/evaluate.py --experiment-dir experiments/config_C --out results/config_C.csv

For every test fold, each of its four inner-split models (best checkpoint by
validation mAP50:95) is evaluated on the test fold. Precision, recall and F1 use
a confidence threshold of 0.65 and IoU 0.5; mAP uses all predictions.

Output: one CSV row per (test fold, model, class) with Class M = moose,
D = deer, A = macro average of the two. Summarise it with scripts/summarize.py.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ltdetr import config  # noqa: E402
from ltdetr.cli import add_experiment_args, experiment_dir  # noqa: E402
from ltdetr.evaluation import cached_predictions, evaluate_predictions, runs_for_fold, split_name  # noqa: E402

COLUMNS = ["Test Fold", "Val Model", "Split", "Class", "Precision", "Recall", "F1",
           "mAP50", "mAP50:95", "GT", "TP", "Detections"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_experiment_args(p)
    p.add_argument("--conf", type=float, default=config.CONF_THRESHOLD, help="confidence threshold (default 0.65)")
    p.add_argument("--out", default=None, help="CSV path (default results/<experiment>.csv)")
    args = p.parse_args()

    exp_dir = experiment_dir(args)
    root = config.data_root(args.data_root)
    out = Path(args.out) if args.out else config.DEFAULT_RESULTS_DIR / f"{exp_dir.name}.csv"

    rows = []
    for i, test_fold in enumerate(config.TEST_FOLDS, start=1):
        for model_idx, run_dir in enumerate(runs_for_fold(exp_dir, test_fold), start=1):
            _, targets, predictions = cached_predictions(run_dir, root, test_fold, use_cache=not args.no_cache)
            metrics = evaluate_predictions(predictions, targets, conf_threshold=args.conf)
            print(f"\nTest {i} - Val {model_idx} ({split_name(run_dir)})")
            for cls, label in (("M", "MOOSE"), ("D", "DEER"), ("A", "Avg")):
                m = metrics[cls]
                print(f"  {label:6s} P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f} "
                      f"mAP50={m['mAP50']:.3f} mAP50:95={m['mAP50:95']:.3f}")
                rows.append([f"Test {i}", f"Val {model_idx}", split_name(run_dir), cls,
                             f"{m['Precision']:.4f}", f"{m['Recall']:.4f}", f"{m['F1']:.4f}",
                             f"{m['mAP50']:.3f}", f"{m['mAP50:95']:.3f}",
                             int(m["GT"]), int(m["TP"]), int(m["Detections"])])

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
