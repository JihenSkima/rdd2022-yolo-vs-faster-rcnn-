# Road damage detection on RDD2022: YOLO vs Faster R-CNN

A controlled comparison of a **one-stage** detector (Ultralytics YOLO) and a **two-stage** detector (torchvision Faster R-CNN) for road damage detection on the labeled part of [RDD2022](https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022).

![Faster R-CNN road damage detection diagram](figures/faster_rcnn_road_damage_diagram.svg)

## Task

2D object detection. The input is a road image, and the output is a set of boxes, each with a class and a score:

| Class | Damage type |
|-------|-------------|
| `D00` | Longitudinal crack |
| `D10` | Transverse crack |
| `D20` | Alligator crack |
| `D40` | Pothole |

## Data

* Kaggle dataset `aliabdelmenam/rdd-2022` (labeled part of RDD2022, YOLO `.txt` labels).
* The three original splits are pooled and re-split **by blocks of consecutive image ids**, per country, to limit near-duplicate leakage between train and test.
* A leakage diagnostic (id adjacency and perceptual-hash near-duplicate check) compares the original split with the one actually used.

## How the comparison is kept fair

* Both models train on **exactly the same images** (same countries, subset and split).
* **Same resolution**: `imgsz` is the long side of the network input for both. Faster R-CNN gets the image padded to a square, like YOLO's letterbox.
* **Same training length**: `epochs` is shared.
* Both start from **COCO-pretrained weights**.
* **Same evaluation code**: torchmetrics mAP, and precision / recall / F1 at IoU 0.5. Score thresholds (global and per class) are chosen on the validation set and applied unchanged to the test set.
* **Same speed protocol**: one image from memory, same precision, warm-up skipped, GPU synchronised, median over about 100 images (preprocessing + network + NMS).

## What the notebook does

1. Configuration (`CFG`)
2. Imports and setup
3. Data selection and block re-split, plus 3b. leakage diagnostic
4. Dataset helpers (YOLO labels to pixel boxes)
5. Sanity checks (box drawing, image sizes)
6. Shared evaluation (AP, F1, confusion matrix, AP per country, speed)
7. Model A: YOLO (Ultralytics)
8. Model B: Faster R-CNN (torchvision), with an optional thin-anchor RPN for cracks
9. Training curves
10. Qualitative comparison on the same test images
11. Comparison table of all runs (mean ± std when several seeds are present)

## Run it

The notebook is written for **Kaggle**.

1. Upload `rdd2022_yolo_vs_faster_rcnn_fixed.ipynb` to Kaggle.
2. Add the dataset `aliabdelmenam/rdd-2022` and turn on a GPU.
3. Check the paths in the first code cell (`root`, `out_dir`).
4. Set `quick = True` for a smoke test of a few minutes, then `quick = False` for the full run.
5. Run all cells. Results are written as `results_<run>.json` in the output folder.

To run it elsewhere, install the dependencies with `pip install -r requirements.txt` and change the paths in `CFG`.

## Caveats

* The test split is **not** the official CRDDC test set (those labels were never released), so numbers are not comparable with the leaderboard.
* The comparison uses a subset of countries and subsampled data (see `CFG`).
* YOLO keeps its own training recipe unless `yolo_aug="matched"` is used, and the model sizes differ (parameters are in the results table).
* The near-duplicate check is a sampled lower bound, and the block re-split assumes that consecutive ids are neighbouring frames.
* With a single seed, differences of about one AP point should not be interpreted.

## Repository layout

```
.
├── rdd2022_yolo_vs_faster_rcnn_fixed.ipynb
├── figures/
│   └── faster_rcnn_road_damage_diagram.svg
├── requirements.txt
└── README.md
```
