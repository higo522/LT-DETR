"""Dataset layout: survey-date folds, cross-validation splits and test sets.

Layout produced by ``scripts/prepare_data.py`` (and expected by every script)::

    5_Fold_CV/
    ├── test_data.yaml                      class names, used for evaluation
    ├── Fold_1_Feb29_Mar11/                 one directory per test fold
    │   ├── images/val/  labels/val/        the held-out TEST set (this fold)
    │   ├── images/train/ labels/train/     the four other folds (tuning runs)
    │   └── CV/heldout_val/
    │       ├── Fold2_val/                  inner CV split: validate on fold 2,
    │       │   ├── images/{train,val}/     train on folds 3, 4, 5
    │       │   └── labels/{train,val}/
    │       ├── Fold3_val/ ...
    │       └── Fold5_val/
    └── Fold_2_Mar01/ ...

5 test folds x 4 inner splits = 20 training runs per configuration.
"""

from __future__ import annotations

import os
import re
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ltdetr import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

ZENODO_RECORD = "20018687"
ZENODO_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files/organized.zip?download=1"


def slugify(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


@dataclass(frozen=True)
class Split:
    """One inner cross-validation split of one test fold."""

    test_fold: str  # e.g. "Fold_1_Feb29_Mar11"
    path: Path  # .../Fold_1_Feb29_Mar11/CV/heldout_val/Fold2_val

    @property
    def name(self) -> str:  # e.g. "Fold2_val"
        return self.path.name

    @property
    def run_name(self) -> str:  # e.g. "Fold_1_Feb29_Mar11/CV/heldout_val/Fold2_val"
        return f"{self.test_fold}/CV/heldout_val/{self.name}"

    @property
    def slug(self) -> str:  # e.g. "fold_1_feb29_mar11_cv_heldout_val_fold2_val"
        return slugify(self.run_name)


def get_all_splits(root: str | os.PathLike) -> list[Split]:
    """All 20 (test fold, inner split) combinations, in a fixed order.

    The index into this list is the SLURM array task id used by slurm/train.sbatch.
    """
    root = Path(root)
    splits = []
    for test_fold in config.TEST_FOLDS:
        heldout_root = root / test_fold / "CV" / "heldout_val"
        for split_path in sorted(p for p in heldout_root.iterdir() if p.is_dir()):
            splits.append(Split(test_fold, split_path))
    return splits


def test_set(root: str | os.PathLike, test_fold: str) -> tuple[Path, Path]:
    """(images dir, labels dir) of the held-out test set of a fold."""
    fold_dir = Path(root) / test_fold
    return fold_dir / "images" / "val", fold_dir / "labels" / "val"


def data_yaml(root: str | os.PathLike) -> Path:
    return Path(root) / "test_data.yaml"


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


# ---------------------------------------------------------------------------
# Building the layout from the Zenodo archive
# ---------------------------------------------------------------------------


def download_zenodo(dest: str | os.PathLike) -> Path:
    """Download organized.zip (≈590 MB) from Zenodo unless it already exists."""
    import urllib.request

    from tqdm import tqdm

    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(ZENODO_URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def extract_zip(zip_path: str | os.PathLike, dest: str | os.PathLike) -> Path:
    """Extract the archive and return the directory holding the survey-date folders."""
    dest = Path(dest)
    source = dest / "organized"
    if not source.is_dir():
        root = dest.resolve()
        with zipfile.ZipFile(zip_path) as z:
            for member in z.namelist():  # refuse members that would land outside dest
                if not (root / member).resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe path in archive: {member}")
            z.extractall(dest)
    return source


def collect_survey_images(source: str | os.PathLike, survey_date: str) -> list[tuple[str, Path, Path | None]]:
    """Find all images of one survey date in the Zenodo layout.

    The archive nests images as <date>/<species>/[survey_N/]images/*.png with a
    sibling labels/ folder. File names repeat across sub-folders, so each image
    gets a unique name built from its sub-folder path.

    Returns (unique name, image path, label path or None) tuples.
    """
    date_dir = Path(source) / survey_date
    items = []
    for img in sorted(date_dir.rglob("*")):
        if img.suffix.lower() not in IMG_EXTS or img.parent.name != "images":
            continue
        sub = img.parent.parent.relative_to(date_dir)  # e.g. moose/survey_1
        unique = "_".join([survey_date, *sub.parts, img.name])
        label = img.parent.parent / "labels" / (img.stem + ".txt")
        items.append((unique, img, label if label.exists() else None))
    return items


def _place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # e.g. different file systems: fall back to copying
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
        return
    shutil.copy2(src, dst)


def _write_fold_items(items, images_dir: Path, labels_dir: Path, mode: str) -> None:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for unique, img, label in items:
        _place(img, images_dir / unique, mode)
        label_dst = labels_dir / (Path(unique).stem + ".txt")
        if label is None:
            label_dst.touch()  # image without a label file = background image
        else:
            _place(label, label_dst, mode)


def build_cv_layout(source: str | os.PathLike, out: str | os.PathLike, mode: str = "hardlink") -> dict:
    """Build the 5-fold cross-survey layout (see module docstring) from extracted data.

    ``mode`` is how files are placed: "hardlink" (default, no extra disk space),
    "copy" or "symlink". Returns per-fold counts.
    """
    out = Path(out)
    fold_items = {
        fold: [item for date in dates for item in collect_survey_images(source, date)]
        for fold, dates in config.FOLDS.items()
    }
    fold_index = {fold: i for i, fold in enumerate(config.TEST_FOLDS, start=1)}

    for test_fold in config.TEST_FOLDS:
        fold_dir = out / test_fold
        others = [f for f in config.TEST_FOLDS if f != test_fold]
        # Held-out test set and the matching "all other folds" training set.
        _write_fold_items(fold_items[test_fold], fold_dir / "images" / "val", fold_dir / "labels" / "val", mode)
        train_all = [it for f in others for it in fold_items[f]]
        _write_fold_items(train_all, fold_dir / "images" / "train", fold_dir / "labels" / "train", mode)
        # Inner CV: each of the other four folds is the validation set once.
        for val_fold in others:
            split_dir = fold_dir / "CV" / "heldout_val" / f"Fold{fold_index[val_fold]}_val"
            train_items = [it for f in others if f != val_fold for it in fold_items[f]]
            _write_fold_items(train_items, split_dir / "images" / "train", split_dir / "labels" / "train", mode)
            _write_fold_items(fold_items[val_fold], split_dir / "images" / "val", split_dir / "labels" / "val", mode)

    names = "\n".join(f"  {k}: {v}" for k, v in config.CLASS_NAMES.items())
    data_yaml(out).write_text(f"names:\n{names}\n")
    return {fold: fold_stats(items) for fold, items in fold_items.items()}


def read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file: (class, cx, cy, w, h) with normalised coordinates."""
    if label_path is None or not Path(label_path).exists():
        return []
    rows = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            rows.append((int(float(parts[0])), *map(float, parts[1:5])))
    return rows


def fold_stats(items) -> dict:
    """Image and annotation counts for a list of (name, image, label) items."""
    images = Counter()
    annotations = Counter()
    for _, _, label in items:
        classes = [row[0] for row in read_yolo_labels(label)]
        annotations.update(config.CLASS_NAMES[c] for c in classes)
        if not classes:
            images["Background"] += 1
        elif 0 in classes:  # paper Table 5 counts frames by species
            images["Moose"] += 1
        else:
            images["Deer"] += 1
    return {
        "images": sum(images.values()),
        "moose_images": images["Moose"],
        "deer_images": images["Deer"],
        "background_images": images["Background"],
        "moose_annotations": annotations["Moose"],
        "deer_annotations": annotations["Deer"],
    }
