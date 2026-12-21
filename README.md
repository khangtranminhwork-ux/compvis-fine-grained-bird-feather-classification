# Fine-Grained Bird Species Classification from Feather Images

Course project (COMP3040 Computer Vision, VinUniversity). Given an image of a single feather, predict the bird species. We use the public [Feathers v1 dataset](https://github.com/feathers-dataset/feathersv1-dataset).

The code is a small modular framework: models, training, testing and plotting are separate stages that communicate only through files, so any stage can be re-run without repeating the others and new models can be added with one file.

**Current status:** data pipeline, framework and the B-CNN benchmark are done. More comparison models (ResNet-50, EfficientNet, ViT/Swin) are in progress. See [Results](#results) and [Roadmap](#roadmap).

## Project layout

```
.
├── data/                      CSV splits from Feathers v1 (train/test, all / top-100 / top-50 species)
├── images/                    images/<order>/<species>/<image>.jpg
├── models/
│   ├── __init__.py            auto-imports every model file in this package
│   └── bcnn.py                B-CNN (VGG16 backbone, symmetric bilinear pooling)
├── registry.py                @register("name"), build_model, resolve_names
├── data.py                    CSV reading, filename -> path index, class map, dataset, transforms
├── train.py                   train one or many models -> weights + history
├── test.py                    evaluate one or many models -> predictions + summary CSV
├── metrics.py                 macro-F1 etc. from the prediction CSVs
├── visualization.py           figures from the CSVs (no GPU needed)
├── requirements.txt
└── outputs_<split>/           created by the scripts (one folder per experiment, see below)
```

## Setup

```bash
pip install -r requirements.txt     # torch, torchvision, pandas, scikit-learn, pillow
pip install matplotlib              # for visualization.py
```

Pretrained ImageNet weights are downloaded automatically on first use (VGG16 is about 528 MB). A CUDA GPU is strongly recommended; the B-CNN runs below were done on a 4 GB laptop RTX 3050.

## Data

Each CSV row has three columns: `filename`, `order`, `species`. The label used for classification is `species`.

Images are expected under `images/<order>/<species>/`. The CSV only stores the filename, so `data.py` scans the image folder once and builds a `filename -> relative path` index. This means the folder naming does not matter. Files listed in a CSV but missing on disk are reported (with a count) and dropped.

Other data behaviour:

- A **10% validation split** is held out from the training CSV, stratified by species with a fixed seed, and used to pick the best checkpoint. The test CSV is never used in training.
- **Preprocessing:** RGB conversion, ImageNet normalisation. Training augmentation is resize to 1.125x the target size, random crop and random horizontal flip. Evaluation is a plain resize.
- The class-to-index mapping is saved to `classes.json` at training time and reloaded at test time so both stages always agree.

Available splits in `data/` (each has a train and test file):

| Split | Files |
|---|---|
| All species (594 classes) | `train_all_species.csv`, `test_all_species.csv` |
| Top 100 species | `train_top_100_species.csv`, `test_top_100_species.csv` |
| Top 50 species | `train_top_50_species.csv`, `test_top_50_species.csv` |

## Usage

Always use a **separate `--out` folder per split** (for example `outputs_top50`), because the class mapping and weights are stored there. Use the same `--out`, `--image-root` and `--img-size` for training and testing.

### 1. Train

```bash
python train.py --models bcnn \
  --train-csv data/train_top_50_species.csv --image-root images --out outputs_top50 \
  --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5
```

`--models` takes one or more names (`--models bcnn resnet50`) or `all`. Models are trained one after another; if one fails the error is logged and the rest continue.

Output per model in `outputs_top50/weights/<model>/`:

- `best.pt` (best validation accuracy), `last.pt`
- `history.csv` (per-epoch train/val loss and accuracy)

Also written once: `outputs_top50/classes.json`.

**Hyperparameters** are resolved in this order: command-line flag, then the model's own `hparams` attribute, then global defaults (lr 1e-3, finetune lr 1e-4, weight decay 5e-4). Gradient clipping defaults to 5.0 (`--clip-grad 0` disables it). Models that define `set_backbone_trainable()` get a frozen-backbone warm-up for `--warmup-epochs` epochs, then full fine-tuning with a cosine schedule.

### 2. Test

```bash
python test.py --models bcnn \
  --test-csv data/test_top_50_species.csv --image-root images --out outputs_top50 \
  --img-size 224 --batch-size 16
```

Use `--weights last` to evaluate `last.pt` instead of `best.pt`.

Output in `outputs_top50/results/`:

- `<model>_predictions.csv`: per image `path, label, pred, confidence, correct`
- `summary.csv`: top-1, top-5 and number of images per model. Existing rows are kept; re-testing a model replaces only that model's row.

### 3. Metrics and figures

```bash
python metrics.py --out outputs_top50 --models bcnn
python visualization.py --out outputs_top50 --models bcnn --image-root images
```

`metrics.py` writes `results/metrics.csv` (accuracy, macro/weighted F1, macro precision/recall).

`visualization.py` reads only CSVs and writes PNGs to `outputs_top50/figures/`: training curves, model comparison, confusion matrix, per-species accuracy, per-order accuracy, confidence histogram, most common confusions, and a gallery of confident mistakes. Use `--only curves compare confusion ...` to select plots and `--models all` to include every model found in the output folder.

## Adding a new model

1. Create `models/<name>.py`.
2. Register a builder:

```python
import torch.nn as nn
from torchvision import models as tvm
from registry import register


class MyNet(nn.Module):
    # optional: per-model defaults (override with command-line flags)
    hparams = dict(lr=1e-3, finetune_lr=1e-4, weight_decay=5e-4)

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        ...

    # optional: enables the frozen-backbone warm-up stage in train.py
    def set_backbone_trainable(self, flag: bool):
        ...

    def forward(self, x):
        ...


@register("mynet")
def build_mynet(num_classes, pretrained=True, **_):
    return MyNet(num_classes, pretrained)
```

3. Run `python train.py --models mynet ...`. Nothing else changes: `models/__init__.py` imports the file automatically, and `test.py`, `metrics.py` and `visualization.py` pick the model up by name.

`test.py` builds models with `pretrained=False` before loading the saved weights, so the builder must accept a `pretrained` argument.

## B-CNN (benchmark)

Symmetric bilinear CNN: an ImageNet-pretrained VGG16 gives conv features (up to relu5_3, before the last pooling); their outer product, averaged over spatial positions, gives a 512x512 descriptor, followed by signed square root, L2 normalisation and a linear classifier. The bilinear step runs in float32 even under mixed precision.

Default hyperparameters (in `models/bcnn.py`): head lr 1.0 during warm-up, fine-tune lr 1e-3, weight decay 1e-5.

> **Why such a large learning rate?** The L2-normalised descriptor has 262,144 dimensions, so each entry is tiny and the linear layer barely updates at normal learning rates. With lr 1e-3 our first run collapsed to predicting one species (5.9% top-1, loss stuck near ln 50). A head learning rate near 1 (as in the original B-CNN training) fixes it.

## Results

Top-50 species split, 224 px input, batch size 16, 20 epochs (5 warm-up), single run, checkpoint from epoch 15, evaluated on the held-out test set (2,063 images):

| Model | Top-1 | Top-5 | Macro-F1 | Params | Train time | Inference / img |
|---|---|---|---|---|---|---|
| B-CNN (VGG16) | 96.3% | 99.6% | 96.0% | 27.8M | 47.9 min | 7.8 ms |

Caveats: one seed; the top-50 subset is easier than the full 594-class task; near-duplicate leakage between train and test has not been checked yet, so the numbers may be optimistic. Hardware: NVIDIA RTX 3050 laptop GPU (4 GB).

## Roadmap

- [x] Data pipeline, modular framework, B-CNN benchmark
- [ ] Automatic recording of training and inference time, parameters and FLOPs
- [ ] More models: ResNet-50, EfficientNet, ViT or Swin, benchmarked under the same protocol and seeds
- [ ] Near-duplicate leakage check; rotation and colour-jitter augmentation
- [ ] Top-100 and all-species experiments
- [ ] Interpretability (Grad-CAM, top-activating channels)
- [ ] Diffusion-based invariance training and counterfactual generation
- [ ] Demo web app

## Team

Truong Hoang Bach (V202300999), Tran Minh Khang (V202301067), Tran Thi Quynh Anh (V202301170).
