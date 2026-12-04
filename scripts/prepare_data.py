"""Download the Zenodo dataset and build the 5-fold cross-survey layout.

    python scripts/prepare_data.py                      # download + build in data/
    python scripts/prepare_data.py --zip organized.zip  # use an existing download
    python scripts/prepare_data.py --source /path/to/organized  # already extracted

Dataset: https://doi.org/10.5281/zenodo.20018687 (a random 50% subset of the
images used in the paper; the full dataset is available from the authors on
request). See ltdetr/data.py for the resulting folder layout.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ltdetr import config  # noqa: E402
from ltdetr.data import build_cv_layout, download_zenodo, extract_zip  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--zip", type=Path, help="path to organized.zip (downloaded if missing)")
    src.add_argument("--source", type=Path, help="already extracted 'organized' folder")
    p.add_argument("--out", type=Path, default=None, help="output root (default: $LTDETR_DATA_ROOT or data/5_Fold_CV)")
    p.add_argument("--mode", choices=["hardlink", "copy", "symlink"], default="hardlink",
                   help="how to place files in the fold folders (default: hardlink, no extra space)")
    args = p.parse_args()

    out = config.data_root(args.out)
    if args.source is None:
        zip_path = args.zip or out.parent / "organized.zip"
        download_zenodo(zip_path)
        source = extract_zip(zip_path, zip_path.parent)
    else:
        source = args.source

    stats = build_cv_layout(source, out, mode=args.mode)
    print(f"Built cross-validation layout in {out}\n")
    header = f"{'Fold':22s}{'images':>8s}{'moose':>8s}{'deer':>8s}{'bckg':>8s}{'moose ann':>11s}{'deer ann':>10s}"
    print(header)
    for fold, s in stats.items():
        print(f"{fold:22s}{s['images']:8d}{s['moose_images']:8d}{s['deer_images']:8d}"
              f"{s['background_images']:8d}{s['moose_annotations']:11d}{s['deer_annotations']:10d}")


if __name__ == "__main__":
    main()
