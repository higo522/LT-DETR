"""Summarise evaluation CSVs into paper-style tables (mean ± std over runs).

    python scripts/summarize.py results/config_C.csv
    python scripts/summarize.py results/config_A.csv results/config_B.csv results/config_C.csv --metric mAP50
    python scripts/summarize.py results/size_config_C.csv --metric mAP50
    python scripts/summarize.py results/config_C.csv --counts

Default: one table per input with mean ± std over all runs (n = 20) for each
class (Moose, Deer, All), like paper Table 7. With several inputs and --metric,
one column per input, like Table 10 (ablation) or Table 8 (object size).
--counts prints GT / TP / TP+FP per test fold averaged over its inner splits
(paper Table 9).
"""

import argparse
from pathlib import Path

import pandas as pd

CLASS_LABELS = {"M": "Moose", "D": "Deer", "A": "All"}
METRICS = ["Precision", "Recall", "F1", "mAP50", "mAP50:95"]


def fmt(series: pd.Series) -> str:
    return f"{series.mean():.2f} ± {series.std():.2f}"


def summary_table(df: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Rows = [Size,] Class; columns = metric; cells = 'mean ± std' over runs."""
    keys = [k for k in ("Size", "Class") if k in df.columns]
    metrics = [m for m in metrics if m in df.columns]
    table = df.groupby(keys, sort=False)[metrics].agg(fmt)
    table["n"] = df.groupby(keys, sort=False).size()
    return table.rename(index=CLASS_LABELS)


def counts_table(df: pd.DataFrame) -> pd.DataFrame:
    """GT, TP and TP+FP per test fold and class, averaged over inner splits."""
    sub = df[df["Class"].isin(["M", "D"])]
    t = sub.groupby(["Test Fold", "Class"])[["GT", "TP", "Detections"]].mean().round(0).astype(int)
    t = t.rename(columns={"Detections": "TP+FP"}).unstack("Class")
    t.columns = [f"{CLASS_LABELS[c]} {m}" for m, c in t.columns]
    t.loc["Total"] = t.sum()
    return t[[c for cls in ("Moose", "Deer") for c in t.columns if c.startswith(cls)]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--metric", choices=METRICS, help="compare several CSVs on one metric")
    p.add_argument("--counts", action="store_true", help="print GT / TP / TP+FP counts per fold")
    p.add_argument("--out", type=Path, help="also save the table as CSV")
    args = p.parse_args()

    frames = {path.stem: pd.read_csv(path) for path in args.csv}
    tables = []
    if args.counts:
        for name, df in frames.items():
            print(f"\n## {name}: counts per test fold (mean over inner splits)\n")
            t = counts_table(df)
            print(t.to_markdown() if _has_tabulate() else t.to_string())
            tables.append(t)
    elif args.metric:
        t = pd.concat({name: summary_table(df, [args.metric])[args.metric] for name, df in frames.items()}, axis=1)
        print(f"\n## {args.metric}: mean ± std over runs\n")
        print(t.to_markdown() if _has_tabulate() else t.to_string())
        tables.append(t)
    else:
        for name, df in frames.items():
            t = summary_table(df)
            print(f"\n## {name}: mean ± std over runs\n")
            print(t.to_markdown() if _has_tabulate() else t.to_string())
            tables.append(t)

    if args.out:
        pd.concat(tables).to_csv(args.out)
        print(f"\nSaved {args.out}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


if __name__ == "__main__":
    main()
