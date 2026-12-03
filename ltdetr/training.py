"""Build and run the lightly-train calls for the cross-validation experiments."""

from __future__ import annotations

import copy
import os
from pathlib import Path

from ltdetr import config
from ltdetr.data import Split


def backbone_weights_path() -> Path:
    """Return the DINOv3 ConvNeXt-Small backbone weights, downloading them if needed.

    Configuration B needs these weights as an explicit file path. lightly-train
    would otherwise fall back to a random backbone. The file is stored in
    lightly-train's model cache ($LIGHTLY_TRAIN_MODEL_CACHE_DIR, default
    ~/.cache/lightly-train/models). On clusters without internet access, copy
    the file there before training.
    """
    # lightly-train 0.13.2 has no public API for this; use the same helper it
    # uses internally, so the file lands where lightly-train expects it.
    from lightly_train._models.dinov3 import dinov3_package

    info = dinov3_package.MODEL_NAME_TO_INFO.get("convnext-small", {})
    if info.get("local_path") != config.DINOV3_BACKBONE_FILE:
        raise RuntimeError(
            f"lightly-train {_lightly_train_version()} does not describe the DINOv3 ConvNeXt-Small "
            f"backbone as expected ({config.DINOV3_BACKBONE_FILE}). The paper used lightly-train==0.13.2."
        )
    try:
        return dinov3_package._maybe_download_weights(model_getter=info)
    except OSError as e:  # urllib errors subclass OSError
        from lightly_train._env import Env

        cache = Env.LIGHTLY_TRAIN_MODEL_CACHE_DIR.value.expanduser().resolve()
        raise RuntimeError(
            f"Could not download the DINOv3 backbone weights ({e}). Without internet access "
            f"(e.g. on cluster compute nodes), download {info['default_weights']} on a machine with "
            f"access and place it at {cache / config.DINOV3_BACKBONE_FILE} "
            f"(set LIGHTLY_TRAIN_MODEL_CACHE_DIR to change the folder)."
        ) from e


def _lightly_train_version() -> str:
    from importlib.metadata import version

    return version("lightly-train")


def train_kwargs(
    config_name: str,
    split: Split,
    out_dir: str | os.PathLike,
    *,
    steps: int | None = None,
    use_wandb: bool = True,
    wandb_project: str | None = None,
) -> dict:
    """Keyword arguments for ``lightly_train.train_object_detection``.

    ``steps`` overrides the configuration's number of steps (warmup scales with
    it). Use it only for quick demos: the paper uses the defaults in
    ``config.CONFIGS``.
    """
    cfg = config.CONFIGS[config_name]
    steps = cfg["steps"] if steps is None else steps
    val_every = min(cfg["val_every_num_steps"], steps)

    model_args = copy.deepcopy(cfg["model_args"])
    if cfg.get("needs_dinov3_backbone"):
        model_args["backbone_weights"] = str(backbone_weights_path())
    # Warmup over the first 10 % of the steps (1200 for Config C). At least 1,
    # because lightly-train divides by the EMA warmup (only matters for --steps < 10).
    model_args["scheduler_warmup_steps"] = max(1, steps // 10)
    model_args["ema_warmup_steps"] = max(1, steps // 10)

    logger_args: dict = {"val_every_num_steps": val_every}
    if use_wandb:
        logger_args["wandb"] = {
            "project": wandb_project or f"LTDETR_{cfg['experiment']}",
            "name": split.run_name,
            "log_model": False,
        }

    return dict(
        out=str(out_dir),
        model=cfg["model"],
        overwrite=True,
        batch_size=config.BATCH_SIZE,
        steps=steps,
        accelerator="gpu",
        devices=1,
        data={
            "path": str(split.path),
            "train": "images/train",
            "val": "images/val",
            "names": dict(config.CLASS_NAMES),
        },
        logger_args=logger_args,
        save_checkpoint_args={
            "save_every_num_steps": 10000,
            "save_last": False,
            # Keep the checkpoint with the highest validation mAP50:95.
            "save_best": True,
        },
        transform_args=copy.deepcopy(config.TRANSFORM_ARGS),
        model_args=model_args,
    )


def run_dir(experiments_dir: str | os.PathLike, config_name: str, split: Split) -> Path:
    """Output directory of one training run, e.g. experiments/config_C/fold_1_..._fold2_val."""
    return Path(experiments_dir) / config.CONFIGS[config_name]["experiment"] / split.slug


def train(
    config_name: str,
    split: Split,
    experiments_dir: str | os.PathLike = config.DEFAULT_EXPERIMENTS_DIR,
    **kwargs,
) -> Path:
    """Train one model on one cross-validation split and return its run directory."""
    import lightly_train

    out_dir = run_dir(experiments_dir, config_name, split)
    lightly_train.train_object_detection(**train_kwargs(config_name, split, out_dir, **kwargs))
    if kwargs.get("use_wandb", True):
        import wandb

        wandb.finish()
    return out_dir
