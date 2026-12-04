# LT-DETR for moose and deer detection in thermal UAV imagery

Code for the paper

> Goto, H., Coops, N.C., Stenhouse, G., Yi, K.M., Hambrecht, L., Solmundson, K. (2026).
> **Automated detection of moose and deer in thermal imagery using unmanned aerial vehicles and deep learning.**
> *Ecological Informatics* 99, 104068. https://doi.org/10.1016/j.ecoinf.2026.104068

Dataset: **Thermal UAV imagery for Moose and Deer Detection** (Zenodo, CC-BY-4.0):
https://doi.org/10.5281/zenodo.20018687

The repository trains and evaluates **LT-DETR** (an RT-DETRv2 detector with a distilled
DINOv3 ConvNeXt-Small backbone, from [LightlyTrain](https://github.com/lightly-ai/lightly-train))
to detect and classify moose (*Alces alces*) and deer (*Odocoileus* spp.) in thermal drone
imagery from southern Manitoba, Canada. It contains:

* the **cross-survey evaluation protocol**: 5 survey-date test folds × 4 inner
  cross-validation splits = 20 models per configuration;
* the **pretraining ablation** (configurations A, B and C; C is the main LT-DETR model);
* evaluation (precision, recall, F1, mAP50, mAP50:95), the confidence-threshold sweep,
  object-size evaluation, summary tables and paired t-tests;
* a notebook that explains the code: [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb).

The YOLOv11 baseline from the paper was trained with
[Ultralytics](https://github.com/ultralytics/ultralytics) and is not part of this repository.

## Contents

```
├── ltdetr/                  shared code
│   ├── config.py            folds, augmentations, configurations A/B/C (paper Table 4)
│   ├── data.py              fold layout, Zenodo download, building the CV splits
│   ├── training.py          builds the lightly-train training call
│   ├── evaluation.py        inference, P/R/F1, mAP, object-size categories
│   └── cli.py               shared command-line options
├── scripts/
│   ├── prepare_data.py      download the dataset and build the 5-fold layout
│   ├── verify_dataset.py    check the layout
│   ├── train.py             train one configuration (one split or all 20)
│   ├── evaluate.py          metrics of all runs on their test folds  -> results/<config>.csv
│   ├── conf_sweep.py        P/R/F1 over confidence thresholds
│   ├── plot_conf_sweep.py   plot the sweep and report the best-F1 threshold
│   ├── size_eval.py         metrics per COCO object-size category
│   ├── summarize.py         mean ± std tables (paper Tables 7–10)
│   ├── ttest.py             paired t-tests between two configurations
│   ├── inference.py         draw predictions on a folder of images
│   └── find_mistakes.py     error analysis: images predicted as both species
├── slurm/                   job-array scripts for HPC clusters
├── notebooks/walkthrough.ipynb
├── requirements.txt         full pinned environment used for the paper
└── pyproject.toml
```

## Installation

Python ≥ 3.11 and an NVIDIA GPU are needed. The paper used `lightly-train==0.13.2`,
`torch==2.9.1` and `supervision==0.27.0`. Other versions may change the results:
for example, the backbone learning rate of configurations B and C is lightly-train's default.

```bash
git clone https://github.com/higo522/LT-DETR.git
cd LT-DETR
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # exact environment
pip install -e ".[notebook]"         # this package + Jupyter for the notebook
```

Training logs go to [Weights & Biases](https://wandb.ai). Run `wandb login`, set
`WANDB_MODE=offline`, or pass `--no-wandb`.

## Data

The thermal frames were sampled at 2 fps from video recorded by a fixed-wing UAV (Superwake SW-117,
Nighthawk 2-V thermal/RGB camera, ~120 m altitude) on six survey dates in February–March 2024, and
cropped to 1280 × 478 px. The Zenodo record contains a **random 50 % subset** of the images used in
the paper (2,393 of 4,787 images, YOLO-format boxes, class 0 = moose, 1 = deer). The full
dataset is available from the authors on request. Results on the public subset will therefore
not exactly match the paper.

```bash
python scripts/prepare_data.py       # downloads organized.zip (590 MB) into data/ and builds the folds
python scripts/verify_dataset.py
```

Survey dates are grouped into five folds. February 29 contained only moose, so it is merged with
March 11:

| Fold | Survey date(s) | Images (paper) | Images (Zenodo subset) |
|---|---|---:|---:|
| 1 | Feb 29 + Mar 11 | 882 | 445 |
| 2 | Mar 1 | 1234 | 598 |
| 3 | Mar 5 | 724 | 359 |
| 4 | Mar 9 | 909 | 464 |
| 5 | Mar 10 | 1038 | 527 |

### Cross-survey evaluation

Each fold is held out once as the **test set**. Each of the remaining four folds serves once as
the **validation set**, and the other three are used for training. All images from one survey
date stay in one partition, so test images come from survey dates the model never saw. The
result is 5 × 4 = 20 models per configuration. Metrics are averaged over the 20 runs; for
significance tests, the four inner runs of each test fold are averaged first (n = 5).

```
data/5_Fold_CV/
├── test_data.yaml
└── Fold_1_Feb29_Mar11/
    ├── images/val, labels/val           test set (fold 1)
    └── CV/heldout_val/
        ├── Fold2_val/images/{train,val}   train on folds 3,4,5 – validate on fold 2
        ├── Fold3_val/ …
        └── …
```

Set `LTDETR_DATA_ROOT` (or pass `--data-root`) if the data lives elsewhere.

## Training

```bash
python scripts/train.py --config C --list        # the 20 splits and their index
python scripts/train.py --config C --task-id 0   # one run
python scripts/train.py --config C --all         # all 20 runs, sequentially
```

| Config | Backbone | Detection head | Steps | lr backbone | lr head |
|---|---|---|---:|---:|---:|
| A | random | random | 120,000 | 1e-4 | 1e-4 |
| B | DINOv3 | random | 72,000 | 1e-6 | 1e-4 |
| **C** (LT-DETR) | DINOv3 → COCO | COCO | 12,000 | 1e-6 | 5e-5 |

All configurations use ConvNeXt-Small, AdamW, batch size 4, 640 × 640 input, linear warmup over
10 % of the steps, EMA weights, horizontal/vertical flips and brightness/contrast jitter (plus
lightly-train's default IoU crop, zoom-out and scale jitter). The checkpoint with the best
validation mAP50:95 is kept (`experiments/config_<X>/<split>/exported_models/exported_best.pt`).
All settings are in [`ltdetr/config.py`](ltdetr/config.py).

One Config C run takes about 1–2 h on a single A100 / RTX A4000. A and B take 6–10× longer.
On a SLURM cluster, all 20 runs can be started as a job array (edit the account and modules first):

```bash
mkdir -p logs
sbatch --export=ALL,CONFIG=C slurm/train.sbatch
sbatch --export=ALL,CONFIG=C slurm/evaluate.sbatch
```

## Evaluation and analysis

```bash
python scripts/evaluate.py --config C                  # -> results/config_C.csv (P/R/F1 at conf 0.65, mAP)
python scripts/summarize.py results/config_C.csv       # Table 7: mean ± std over the 20 runs
python scripts/summarize.py results/config_C.csv --counts      # Table 9: GT / TP / TP+FP per fold

python scripts/conf_sweep.py --config C                # P/R/F1 for thresholds 0.05–0.95
python scripts/plot_conf_sweep.py results/conf_sweep_config_C.csv

python scripts/size_eval.py --config C                 # Table 8: small / medium / large objects
python scripts/summarize.py results/size_config_C.csv --metric mAP50

python scripts/summarize.py results/config_A.csv results/config_B.csv results/config_C.csv --metric mAP50  # Table 10
python scripts/ttest.py results/config_B.csv results/config_C.csv     # paired t-tests (n = 5 test folds)
```

A prediction is a true positive if it has the correct class and IoU ≥ 0.5 with a ground-truth
box. Precision, recall and F1 use a confidence threshold of 0.65 (the best-F1 threshold for
LT-DETR). mAP50 and mAP50:95 are computed over all predictions. "All" is the mean of the
moose and deer values. Predictions are cached in each run folder (`test_predictions.pkl`), so
the evaluation scripts only run inference once.

Other tools:

```bash
python scripts/inference.py --checkpoint <run>/exported_models/exported_best.pt --input <images> --output <dir>
python scripts/find_mistakes.py --checkpoint <...>.pt --images data/5_Fold_CV/Fold_4_Mar09/images/val --output mistakes/
```

## Results in the paper

LT-DETR (Config C), mean ± std over 20 runs (paper Table 7), full dataset:

| Class | Precision | Recall | F1 | AP50 | AP50:95 |
|---|---|---|---|---|---|
| Moose | 0.72 ± 0.19 | 0.70 ± 0.17 | 0.68 ± 0.13 | 0.77 ± 0.11 | 0.56 ± 0.07 |
| Deer | 0.77 ± 0.17 | 0.54 ± 0.21 | 0.62 ± 0.20 | 0.67 ± 0.19 | 0.39 ± 0.14 |
| All | 0.75 ± 0.14 | 0.62 ± 0.17 | 0.65 ± 0.15 | 0.72 ± 0.14 | 0.47 ± 0.10 |

Pretraining ablation, AP50 (paper Table 10):

| Class | A | B | C |
|---|---|---|---|
| Moose | 0.67 ± 0.13 | 0.70 ± 0.11 | 0.77 ± 0.11 |
| Deer | 0.49 ± 0.19 | 0.53 ± 0.20 | 0.67 ± 0.19 |
| All | 0.58 ± 0.13 | 0.62 ± 0.14 | 0.72 ± 0.14 |

For comparison, YOLOv11-Large reached P = 0.58, R = 0.53, AP50 = 0.59 (All).

## Notebook

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) explains how the code works, using the
public data. It covers the dataset and folds (example frames, object sizes), the cross-survey splits, the three
configurations and the exact training call, and a worked example of how precision, recall, F1 and mAP are
computed. Training and evaluating a real model are included but switched off by default (`RUN_TRAINING`,
`CHECKPOINT`), because one Config C run needs 1–2 hours on a 16 GB+ GPU. The rest runs in a few minutes
(the first run downloads the dataset).

## Citation

```bibtex
@article{goto2026moose,
  title   = {Automated detection of moose and deer in thermal imagery using unmanned aerial vehicles and deep learning},
  author  = {Goto, Hiroto and Coops, Nicholas C. and Stenhouse, Gordon and Yi, Kwang Moo and Hambrecht, Leonard and Solmundson, Kirsten},
  journal = {Ecological Informatics},
  volume  = {99},
  pages   = {104068},
  year    = {2026},
  doi     = {10.1016/j.ecoinf.2026.104068}
}

@dataset{goto2026thermal,
  title     = {Thermal UAV imagery for Moose and Deer Detection},
  author    = {Goto, Hiroto},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.20018687}
}
```

## License and acknowledgements

Code: [MIT](LICENSE). Dataset: CC-BY-4.0. This project uses
[LightlyTrain](https://github.com/lightly-ai/lightly-train) (LT-DETR, DINOv3 backbones) and
[supervision](https://github.com/roboflow/supervision) for evaluation.
