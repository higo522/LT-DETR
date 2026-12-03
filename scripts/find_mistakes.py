"""Error analysis: find images where a model predicts both moose and deer.

    python scripts/find_mistakes.py --checkpoint <run>/exported_models/exported_best.pt \
        --images data/5_Fold_CV/Fold_4_Mar09/images/val --output mistakes/fold4

Mixed moose + deer predictions usually point at inter-species confusion. Hits
are split by ground truth:
  mixed_multi_gt/   image has >= 2 GT animals (could be a real mixed group)
  mixed_single_gt/  image has <= 1 GT animal (one animal labelled as both species)
Each category gets the original image, an annotated copy, a JSON file with GT
and predictions, and an index.json listing the images.
"""

import argparse
import json
from pathlib import Path

import lightly_train
import matplotlib.pyplot as plt
import torch
from torchvision import io, utils

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MOOSE, DEER = 0, 1


def load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> tuple[list[int], list[list[float]]]:
    """YOLO label file -> (class ids, xyxy pixel boxes). Missing file = no GT."""
    labels, boxes = [], []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            boxes.append([(cx - bw / 2) * img_w, (cy - bh / 2) * img_h, (cx + bw / 2) * img_w, (cy + bh / 2) * img_h])
            labels.append(cid)
    return labels, boxes


def labels_dir_for(images_dir: Path) -> Path:
    """.../images/val -> .../labels/val (YOLO layout)."""
    parts = list(images_dir.parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        return Path(*parts)
    return images_dir.parent / "labels"


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--threshold", type=float, default=0.65)
    args = p.parse_args()

    model = lightly_train.load_model(str(args.checkpoint))
    labels_root = labels_dir_for(args.images)
    out_dirs = {"multi": args.output / "mixed_multi_gt", "single": args.output / "mixed_single_gt"}
    hits = {k: [] for k in out_dirs}

    for img_path in sorted(f for f in args.images.rglob("*") if f.suffix.lower() in IMG_EXTS):
        rel = img_path.relative_to(args.images)
        pred = model.predict(str(img_path), threshold=args.threshold)
        labels = pred["labels"]
        if not ((labels == MOOSE).any() and (labels == DEER).any()):
            continue

        img = io.read_image(str(img_path), mode=io.ImageReadMode.RGB)
        gt_labels, gt_boxes = load_yolo_gt((labels_root / rel).with_suffix(".txt"), img.shape[2], img.shape[1])
        category = "multi" if len(gt_labels) >= 2 else "single"
        base = out_dirs[category]
        for sub in ("images", "annotated", "meta"):
            (base / sub / rel).parent.mkdir(parents=True, exist_ok=True)

        (base / "images" / rel).write_bytes(img_path.read_bytes())
        names = [f"{model.classes[int(c)]} {float(s):.2f}" for c, s in zip(labels, pred["scores"])]
        drawn = utils.draw_bounding_boxes(image=img, boxes=pred["bboxes"].cpu(), labels=names)
        plt.imsave(base / "annotated" / rel.with_suffix(".png"), drawn.permute(1, 2, 0).numpy())
        meta = {
            "image": str(rel),
            "checkpoint": str(args.checkpoint),
            "threshold": args.threshold,
            "gt": {"labels": gt_labels, "boxes_xyxy": gt_boxes},
            "predictions": [
                {"class_id": int(c), "class_name": model.classes[int(c)], "score": float(s), "box_xyxy": b.tolist()}
                for c, s, b in zip(labels.cpu(), pred["scores"].cpu(), pred["bboxes"].cpu())
            ],
        }
        (base / "meta" / rel.with_suffix(".json")).write_text(json.dumps(meta, indent=2))
        hits[category].append(str(rel))

    for k, d in out_dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.json").write_text(json.dumps(hits[k], indent=2))
        print(f"{d.name}: {len(hits[k])} images")


if __name__ == "__main__":
    main()
