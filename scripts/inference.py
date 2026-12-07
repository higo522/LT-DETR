"""Run a trained model on a folder of images and save them with predicted boxes.

    python scripts/inference.py --checkpoint experiments/config_C/<run>/exported_models/exported_best.pt \
        --input path/to/images --output predictions/

The folder structure under --input is mirrored under --output.
"""

import argparse
from pathlib import Path

import lightly_train
import matplotlib.pyplot as plt
from torchvision import io, utils

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path, help="image or folder of images (searched recursively)")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--threshold", type=float, default=0.65, help="confidence threshold (default 0.65)")
    args = p.parse_args()

    model = lightly_train.load_model(str(args.checkpoint))
    images = [args.input] if args.input.is_file() else sorted(
        f for f in args.input.rglob("*") if f.suffix.lower() in IMG_EXTS)
    base = args.input.parent if args.input.is_file() else args.input

    for img_path in images:
        pred = model.predict(str(img_path), threshold=args.threshold)
        image = io.read_image(str(img_path), mode=io.ImageReadMode.RGB)
        drawn = utils.draw_bounding_boxes(
            image=image,
            boxes=pred["bboxes"].cpu(),
            labels=[f"{model.classes[int(c)]} {float(s):.2f}" for c, s in zip(pred["labels"], pred["scores"])],
            colors=["orange" if int(c) == 0 else "lime" for c in pred["labels"]],
        )
        out_path = args.output / img_path.relative_to(base)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(out_path.with_suffix(".png"), drawn.permute(1, 2, 0).numpy())
        print(f"{img_path.name}: {len(pred['labels'])} detections -> {out_path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
