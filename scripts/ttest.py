"""Paired t-tests between two models or configurations (paper Section 2.8).

    python scripts/ttest.py results/config_B.csv results/config_C.csv
    python scripts/ttest.py results/size_config_B.csv results/size_config_C.csv --metric mAP50

Results of the four inner cross-validation splits of each test fold are first
averaged; a two-tailed paired t-test is then run across the five test-fold
averages (n = 5), separately for moose, deer and their mean. Note that the five
observations are not fully independent (training sets overlap) and n is small.
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

CLASS_LABELS = {"M": "Moose", "D": "Deer", "A": "All"}
METRICS = ["Precision", "Recall", "F1", "mAP50", "mAP50:95"]


def fold_means(df: pd.DataFrame, metrics) -> pd.DataFrame:
    keys = [k for k in ("Size", "Class") if k in df.columns] + ["Test Fold"]
    return df.groupby(keys)[metrics].mean()


def paired_tests(a: pd.DataFrame, b: pd.DataFrame, metrics=METRICS, alpha=0.05) -> pd.DataFrame:
    metrics = [m for m in metrics if m in a.columns and m in b.columns]
    fa, fb = fold_means(a, metrics), fold_means(b, metrics)
    fa, fb = fa.align(fb, join="inner")
    group_keys = [n for n in fa.index.names if n != "Test Fold"]
    rows = []
    for group, ga in fa.groupby(level=group_keys, sort=False):
        gb = fb.loc[ga.index]
        group = group if isinstance(group, tuple) else (group,)
        for m in metrics:
            res = stats.ttest_rel(ga[m], gb[m], nan_policy="omit")
            rows.append({**dict(zip(group_keys, group)), "Metric": m, "n": len(ga),
                         "Mean A": ga[m].mean(), "Mean B": gb[m].mean(),
                         "t": res.statistic, "p": res.pvalue, "Significant": res.pvalue < alpha})
    out = pd.DataFrame(rows)
    if "Class" in out:
        out["Class"] = out["Class"].map(CLASS_LABELS)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", type=Path, help="results CSV of model A")
    p.add_argument("b", type=Path, help="results CSV of model B")
    p.add_argument("--metric", choices=METRICS, action="append", help="restrict to these metrics (repeatable)")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", type=Path, help="also save the table as CSV")
    args = p.parse_args()

    table = paired_tests(pd.read_csv(args.a), pd.read_csv(args.b), args.metric or METRICS, args.alpha)
    print(f"A = {args.a.stem}, B = {args.b.stem}; two-tailed paired t-test over test folds\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
