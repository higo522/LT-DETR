"""Check that the cross-validation layout is complete and consistent.

    python scripts/verify_dataset.py [--data-root data/5_Fold_CV]

For every test fold, train + val + test of each inner split must add up to the
same total (every image used exactly once per split).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ltdetr import config  # noqa: E402
from ltdetr.data import list_images  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None)
    root = config.data_root(p.parse_args().data_root)

    grand_totals = set()
    for test_fold in config.TEST_FOLDS:
        test_size = len(list_images(root / test_fold / "images" / "val"))
        heldout_root = root / test_fold / "CV" / "heldout_val"
        print(f"\n{test_fold}  (test set: {test_size} images)")

        fold_totals = set()
        for split_path in sorted(p for p in heldout_root.iterdir() if p.is_dir()):
            train = len(list_images(split_path / "images" / "train"))
            val = len(list_images(split_path / "images" / "val"))
            missing = [img.name for sub in ("train", "val") for img in list_images(split_path / "images" / sub)
                       if not (split_path / "labels" / sub / (img.stem + ".txt")).exists()]
            total = train + val + test_size
            fold_totals.add(total)
            grand_totals.add(total)
            note = f"  {len(missing)} images without label file" if missing else ""
            print(f"  {split_path.name:12s} train={train:5d}  val={val:5d}  train+val+test={total}{note}")

        print(f"  -> {'OK' if len(fold_totals) == 1 else f'MISMATCH {fold_totals}'}")

    print(f"\nAcross all 5 test folds: {'all totals match' if len(grand_totals) == 1 else f'MISMATCH {grand_totals}'}")


if __name__ == "__main__":
    main()
