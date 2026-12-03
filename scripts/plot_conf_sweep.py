"""Plot mean precision / recall / F1 against the confidence threshold.

    python scripts/plot_conf_sweep.py results/conf_sweep_config_C.csv

Uses the macro-average rows (Class == "A") and averages them over all runs.
Saves the figure next to the CSV and prints the best-F1 threshold.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def mean_curve(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return (
        df[df["Class"] == "A"]
        .groupby("Conf Threshold")[["Precision", "Recall", "F1"]]
        .mean()
        .reset_index()
        .sort_values("Conf Threshold")
    )


def plot(avg: pd.DataFrame, n_runs: int, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))
    for metric, color in (("Precision", "steelblue"), ("Recall", "darkorange"), ("F1", "seagreen")):
        ax.plot(avg["Conf Threshold"], avg[metric], color=color, marker="o", markersize=4, linewidth=2, label=metric)
    best = avg.loc[avg["F1"].idxmax()]
    ax.axvline(best["Conf Threshold"], color="grey", linestyle=":", label=f"best F1 @ {best['Conf Threshold']:.2f}")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Precision / recall / F1 vs confidence threshold\n(macro average of moose and deer, mean over {n_runs} runs)")
    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(avg["Conf Threshold"])
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    return ax


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    n_runs = df.groupby(["Test Fold", "Val Model"]).ngroups
    avg = mean_curve(args.csv)
    ax = plot(avg, n_runs)
    plt.tight_layout()
    png = args.csv.with_suffix(".png")
    plt.savefig(png, dpi=150)
    print(f"Saved {png}")
    if args.show:
        plt.show()

    print(f"\nThreshold averages (macro average over {n_runs} runs):")
    print(avg.to_string(index=False, float_format="%.4f"))
    best = avg.loc[avg["F1"].idxmax()]
    print(f"\nBest mean F1 = {best['F1']:.4f} at confidence {best['Conf Threshold']:.2f}")
    del ax


if __name__ == "__main__":
    main()
