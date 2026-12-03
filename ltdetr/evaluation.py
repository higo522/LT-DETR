"""Inference and detection metrics (precision, recall, F1, mAP50, mAP50:95).

Metric definitions follow paper Section 2.6:
* Precision / recall / F1 come from a supervision confusion matrix at a fixed
  confidence threshold (0.65) and IoU 0.5.
* mAP50 and mAP50:95 come from supervision's MeanAveragePrecision over all
  predictions (no confidence threshold).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import supervision as sv
from tqdm import tqdm

from ltdetr import config

CLASS_LIST = [config.CLASS_NAMES[i] for i in sorted(config.CLASS_NAMES)]
EPS = 1e-9


def checkpoint_path(run_dir: str | os.PathLike) -> Path:
    """Exported checkpoint with the best validation mAP50:95 of a training run."""
    return Path(run_dir) / "exported_models" / "exported_best.pt"


def load_test_dataset(root: str | os.PathLike, test_fold: str) -> sv.DetectionDataset:
    from ltdetr.data import data_yaml, test_set

    images_dir, labels_dir = test_set(root, test_fold)
    return sv.DetectionDataset.from_yolo(str(images_dir), str(labels_dir), str(data_yaml(root)))


def predict(model, ds: sv.DetectionDataset, desc: str = "") -> tuple[list[str], list[sv.Detections], list[sv.Detections]]:
    """Run the model on every image (threshold 0, keep all predictions).

    Returns (image paths, ground-truth detections, predicted detections).
    """
    paths, targets, predictions = [], [], []
    for path, _image, gt in tqdm(ds, desc=desc):
        raw_output = model.predict(path, threshold=0)
        predictions.append(
            sv.Detections(
                xyxy=raw_output["bboxes"].cpu().numpy(),
                confidence=raw_output["scores"].cpu().numpy(),
                class_id=raw_output["labels"].cpu().numpy().astype(int),
            )
        )
        targets.append(gt)
        paths.append(path)
    return paths, targets, predictions


def cached_predictions(run_dir: str | os.PathLike, root: str | os.PathLike, test_fold: str, use_cache: bool = True):
    """Predictions of a run's best checkpoint on its test fold, cached on disk.

    Evaluation, the confidence sweep and the object-size evaluation all need the
    same predictions. They are stored in <run_dir>/test_predictions.pkl and
    recomputed if the checkpoint or the test set changes.
    """
    import lightly_train

    ckpt = checkpoint_path(run_dir)
    cache = Path(run_dir) / "test_predictions.pkl"
    key = (str(ckpt.resolve()), ckpt.stat().st_mtime, str(Path(root).resolve()), test_fold)
    if use_cache and cache.exists():
        with open(cache, "rb") as f:
            stored = pickle.load(f)
        if stored["key"] == key:
            return stored["paths"], stored["targets"], stored["predictions"]

    model = lightly_train.load_model(str(ckpt))
    ds = load_test_dataset(root, test_fold)
    paths, targets, predictions = predict(model, ds, desc=Path(run_dir).name)
    if use_cache:
        with open(cache, "wb") as f:
            pickle.dump({"key": key, "paths": paths, "targets": targets, "predictions": predictions}, f)
    return paths, targets, predictions


def confusion_matrix(predictions, targets, conf_threshold=config.CONF_THRESHOLD, iou_threshold=config.IOU_THRESHOLD) -> np.ndarray:
    """3x3 matrix: rows = ground truth (Moose, Deer, background), cols = prediction."""
    return sv.ConfusionMatrix.from_detections(
        predictions=predictions,
        targets=targets,
        classes=CLASS_LIST,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    ).matrix


def prf_from_confusion(cm: np.ndarray) -> dict[str, dict[str, float]]:
    """Precision, recall and F1 per class plus their macro average ("A").

    FP of a class = everything predicted as that class that is not a TP
    (other species and background). FN = every GT box of that class that was
    not matched correctly (other species and missed).
    """
    TP_M = cm[0, 0]; TP_D = cm[1, 1]
    FP_M = cm[:, 0].sum() - TP_M; FP_D = cm[:, 1].sum() - TP_D
    FN_M = cm[0, :].sum() - TP_M; FN_D = cm[1, :].sum() - TP_D

    precision_m = TP_M / (TP_M + FP_M + EPS)
    recall_m = TP_M / (TP_M + FN_M + EPS)
    F1_m = 2 * precision_m * recall_m / (precision_m + recall_m + EPS)

    precision_d = TP_D / (TP_D + FP_D + EPS)
    recall_d = TP_D / (TP_D + FN_D + EPS)
    F1_d = 2 * precision_d * recall_d / (precision_d + recall_d + EPS)

    return {
        "M": {"Precision": precision_m, "Recall": recall_m, "F1": F1_m,
              "GT": cm[0, :].sum(), "TP": TP_M, "Detections": cm[:, 0].sum()},
        "D": {"Precision": precision_d, "Recall": recall_d, "F1": F1_d,
              "GT": cm[1, :].sum(), "TP": TP_D, "Detections": cm[:, 1].sum()},
        "A": {"Precision": (precision_m + precision_d) / 2,
              "Recall": (recall_m + recall_d) / 2,
              "F1": (F1_m + F1_d) / 2,
              "GT": cm[:2, :].sum(), "TP": TP_M + TP_D, "Detections": cm[:, :2].sum()},
    }


def map_per_class(predictions, targets) -> dict[str, dict[str, float]]:
    """mAP50 and mAP50:95 per class and averaged over classes."""
    from supervision.metrics import MeanAveragePrecision

    ap = MeanAveragePrecision().update(predictions, targets).compute().ap_per_class
    # ap has one row per class present and one column per IoU threshold (0.50:0.95).
    return {
        "M": {"mAP50": ap[0, 0], "mAP50:95": ap[0].mean()},
        "D": {"mAP50": ap[1, 0], "mAP50:95": ap[1].mean()},
        "A": {"mAP50": ap[:, 0].mean(), "mAP50:95": ap.mean()},
    }


def evaluate_predictions(predictions, targets, conf_threshold=config.CONF_THRESHOLD) -> dict[str, dict[str, float]]:
    """All metrics for one model on one test set, keyed by class M / D / A."""
    prf = prf_from_confusion(confusion_matrix(predictions, targets, conf_threshold))
    maps = map_per_class(predictions, targets)
    return {c: {**prf[c], **maps[c]} for c in ("M", "D", "A")}


def runs_for_fold(experiment_dir: str | os.PathLike, test_fold: str) -> list[Path]:
    """Run directories of one test fold (one per inner split), sorted.

    Runs without an exported best checkpoint (unfinished or failed) are skipped
    with a warning.
    """
    import warnings

    from ltdetr.data import slugify

    exp = Path(experiment_dir)
    if not exp.is_dir():
        raise FileNotFoundError(f"Experiment folder not found: {exp}")
    prefix = slugify(test_fold)
    runs = []
    for d in sorted(d for d in exp.iterdir() if d.is_dir() and d.name.startswith(prefix)):
        if checkpoint_path(d).exists():
            runs.append(d)
        else:
            warnings.warn(f"Skipping {d.name}: no {checkpoint_path(d).relative_to(d)}", stacklevel=2)
    if len(runs) != 4:
        warnings.warn(f"{test_fold}: expected 4 runs, found {len(runs)} in {exp}", stacklevel=2)
    return runs


def split_name(run_dir: Path) -> str:
    """'fold_1_feb29_mar11_cv_heldout_val_fold2_val' -> 'Fold2_val'."""
    return run_dir.name.rsplit("_", 2)[-2].capitalize() + "_val"



# ---------------------------------------------------------------------------
# Object-size evaluation (paper Section 2.6, Table 8)
# ---------------------------------------------------------------------------

# COCO area thresholds in px² after resizing the image to 640 px width.
SIZE_BINS = {"Small": (0, 32**2), "Medium": (32**2, 96**2), "Large": (96**2, float("inf"))}
SIZE_REFERENCE_WIDTH = 640


def image_size_category(image_path: str, target: sv.Detections) -> str | None:
    """COCO size category of an image, from its largest ground-truth box.

    Box areas are rescaled to a 640 px image width. Images without ground truth
    (background) have no category and return None.
    """
    from PIL import Image

    if len(target) == 0:
        return None
    with Image.open(image_path) as im:
        width = im.width
    scale = SIZE_REFERENCE_WIDTH / width
    area = float(target.area.max()) * scale**2
    for name, (lo, hi) in SIZE_BINS.items():
        if lo <= area < hi:
            return name
    return None


def map_by_class_id(predictions, targets) -> dict[str, dict[str, float]]:
    """Like map_per_class, but safe when a class is missing from the subset (gives NaN)."""
    from supervision.metrics import MeanAveragePrecision

    res = MeanAveragePrecision().update(predictions, targets).compute()
    rows = {int(c): res.ap_per_class[i] for i, c in enumerate(res.matched_classes)}
    present = {int(c) for t in targets for c in t.class_id}
    out = {}
    for key, cid in (("M", 0), ("D", 1)):
        ap = rows.get(cid) if cid in present else None
        out[key] = {"mAP50": float(ap[0]) if ap is not None else np.nan,
                    "mAP50:95": float(ap.mean()) if ap is not None else np.nan}
    out["A"] = {m: float(np.nanmean([out["M"][m], out["D"][m]])) for m in ("mAP50", "mAP50:95")}
    return out
