# Fine-Grained Bird Species Classification from Feather Images

Course project (COMP3040 Computer Vision, VinUniversity). Given an image of a single feather, predict the bird species. We use the public [Feathers v1 dataset](https://github.com/feathers-dataset/feathersv1-dataset).

The code is a small modular framework: models, training, testing and plotting are separate stages that communicate through files, so a stage can be re-run on its own and a new model can be added with one file.

**Current status:** four backbones, each with and without handcrafted features, are benchmarked on the top-100 species split, with an interpretability analysis (Grad-CAM, top-activating channels), a padding ablation and a robustness test. The four backbones without handcrafted features have also been trained with augmentation and generated backgrounds. See the [interpretability report](CompVis_interpretability_report.pdf) and the [augmentation report](docs/augmentation_report.md).

## Results

Top-100 species, 224 px, batch size 16, 20 epochs (5 warm-up), seed 42, best validation checkpoint, 2,988 test images.

| Model | Top-1 (%) | Top-5 (%) | Macro-F1 (%) | Params (M) | Train (min) | ms / image |
|---|---|---|---|---|---|---|
| ResNet-50 | **97.86** | 99.70 | **97.73** | 23.7 | 31.9 | 9.59 |
| ResNet-50 fusion | 97.09 | 99.67 | 96.80 | 26.4 | 32.3 | 8.99 |
| Swin-T fusion | 97.05 | **99.77** | 96.93 | 30.3 | 43.4 | 10.58 |
| Swin-T | 96.99 | **99.77** | 96.80 | 27.6 | 42.2 | 10.77 |
| EfficientNet-B0 fusion | 96.29 | 99.60 | 96.07 | 6.9 | 24.0 | **7.08** |
| EfficientNet-B0 | 95.85 | 99.33 | 95.62 | **4.1** | **23.3** | 7.10 |
| B-CNN fusion | 95.48 | 99.43 | 95.13 | 43.7 | 52.4 | 11.13 |
| B-CNN | 95.15 | 99.23 | 94.92 | 40.9 | 52.2 | 11.80 |

![Accuracy with 95% intervals](outputs_top100/figures/compare/01_leaderboard.png)

![Accuracy against cost](outputs_top100/figures/compare/04_accuracy_vs_cost.png)

- ResNet-50 has the highest accuracy. Its lead over Swin-T and Swin-T fusion is not statistically significant (McNemar test, Holm correction).
- Handcrafted features give no clear gain. ResNet-50 is significantly worse with them.
- EfficientNet-B0 is the most efficient choice.

Caveats: one seed; no per-model hyperparameter tuning; fusion inference times exclude handcrafted feature extraction. No byte-identical or near-identical train/test images were found, but some train and test images appear to come from the same specimen sheet. The provided split is not grouped by specimen, so accuracy on unseen specimens may be considerably lower.

A single B-CNN run on the top-50 split was used beforehand as a pilot to check that the pipeline runs end to end. It is not part of the benchmark.

## Interpretability

Inference only, on the trained weights:

```bash
python interpret.py --models resnet50 bcnn efficientnet_b0 swin_t
```

Results are in `outputs_top100/explain/`. In the deletion test, the hottest 20% of each Grad-CAM map is hidden in 200 test images and the drop in predicted-class probability is compared with hiding the same shape elsewhere.

| Model | Hot region hidden | Shifted region hidden |
|---|---|---|
| ResNet-50 | 0.457 | 0.127 |
| Swin-T | 0.214 | 0.074 |
| B-CNN | 0.589 | 0.335 |
| EfficientNet-B0 | 0.930 | 0.912 |

- ResNet-50's heatmaps pass the test most clearly. The test cannot validate EfficientNet-B0's.
- Species scores are spread over many channels, and the leading channels are mostly not specific to one species.
- Several leading ResNet-50 channels respond mainly around the feather. Background cues and feather outline have not been separated.

## Robustness

Each test image is changed in one way at a time (lighting, colour, orientation or background), and we count how often the model's prediction differs from its prediction on the unchanged image. Values are percentages, **stretched / padded**, averaged over the changes in each group. Lower is more robust.

| Model | Lighting | Colour | Orientation | Background |
|---|---|---|---|---|
| ResNet-50 | 13.2 / 13.7 | 24.9 / 33.0 | 35.2 / 26.8 | 48.3 / 47.8 |
| ResNet-50 fusion | 12.0 / 14.9 | 21.9 / 27.9 | 33.7 / 29.8 | 44.6 / 45.2 |
| B-CNN | 16.3 / 19.1 | 17.4 / 24.7 | 38.2 / 30.9 | 46.0 / 45.8 |
| B-CNN fusion | 14.9 / 18.2 | 17.4 / 22.8 | 37.1 / 31.5 | 42.6 / 44.4 |
| EfficientNet-B0 | 15.2 / 14.7 | 17.8 / 29.9 | 56.4 / 23.6 | 66.7 / 42.6 |
| EfficientNet-B0 fusion | 14.6 / 13.9 | 17.0 / 27.0 | 55.3 / 25.6 | 57.4 / 42.2 |
| Swin-T | 6.8 / 8.2 | 18.8 / 26.6 | 22.8 / 18.1 | 41.7 / 45.4 |
| Swin-T fusion | 6.7 / 8.9 | 18.9 / 24.1 | 25.9 / 23.5 | 41.3 / 43.1 |

- Greyscale changes over half of the predictions on average, while a horizontal flip changes under 5%.
- Stretched models are much more sensitive to rotations of 15 and 30 degrees than padded ones.
- Fusion has no consistent effect.
- Background figures cover the 2,632 of 2,988 images with a usable mask, and include the effect of mask errors.
- Group averages depend on the chosen strength of each change, so compare models within a column.

```bash
python robustness.py --preview    # example images of every change
python robustness.py              # stretched models
python robustness.py --out outputs_top100_pad --padding
```

Results are in `<out>/robustness/summary.csv`. Finished conditions are reused, so delete `<out>/robustness/predictions/` after retraining or changing a condition. The first run downloads the U2-Net weights and saves masks to `<out>/robustness_masks_u2net/`.

## Augmentation and generated backgrounds

Three setups are compared: **baseline** (crop and flip), **aug** (plus rotation and colour jitter) and **aug + bg** (plus Stable Diffusion backgrounds behind the feather).

<!-- BEGIN:clean -->
| Model | Training | Top-1 (%) | Macro-F1 (%) | ECE (%) | Train (min) | Mean top-1 over all changes (%) |
| --- | --- | --- | --- | --- | --- | --- |
| resnet50 | baseline | 97.86 | 97.73 | 0.85 | 31.9 | 62.3 |
| resnet50 | aug | 96.39 | 96.11 | 1.04 | 38.8 | 72.2 |
| resnet50 | aug + bg | 93.61 | 93.21 | 1.45 | 45.4 | 75.3 |
| efficientnet_b0 | baseline | 95.85 | 95.62 | 1.98 | 23.3 | 56.3 |
| efficientnet_b0 | aug | 93.81 | 93.22 | 3.35 | 37.5 | 74.7 |
| efficientnet_b0 | aug + bg | 90.39 | 89.60 | 4.31 | 43.8 | 73.7 |
| bcnn | baseline | 95.15 | 94.92 | 13.72 | 52.2 | 61.3 |
| bcnn | aug | 89.66 | 87.95 | 15.52 | 56.3 | 65.7 |
| bcnn | aug + bg | 84.00 | 80.97 | 16.46 | 59.0 | 62.8 |
| swin_t | baseline | 96.99 | 96.80 | 0.83 | 42.2 | 76.7 |
| swin_t | aug | 94.88 | 94.41 | 1.43 | 46.6 | 79.8 |
| swin_t | aug + bg | 92.94 | 92.32 | 1.26 | 49.6 | 81.0 |
<!-- END:clean -->

Predictions changed (%), lower is better:

<!-- BEGIN:changed -->
| Model | Training | Background | Lighting | Colour | Orientation | Quality | Noise |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | baseline | 48.3 | 13.2 | 24.9 | 35.2 | 22.1 | 88.3 |
| resnet50 | aug | 42.0 | 3.8 | 22.0 | 11.5 | 19.6 | 81.5 |
| resnet50 | aug + bg | 13.2 | 4.9 | 17.9 | 15.1 | 23.4 | 76.4 |
| efficientnet_b0 | baseline | 66.7 | 15.2 | 17.8 | 56.4 | 32.3 | 72.1 |
| efficientnet_b0 | aug | 33.8 | 4.2 | 16.0 | 13.4 | 22.1 | 68.9 |
| efficientnet_b0 | aug + bg | 18.8 | 5.5 | 15.8 | 16.6 | 24.6 | 72.2 |
| bcnn | baseline | 46.0 | 16.3 | 17.4 | 38.2 | 33.6 | 87.2 |
| bcnn | aug | 41.6 | 6.6 | 19.0 | 18.4 | 37.1 | 88.2 |
| bcnn | aug + bg | 20.3 | 9.5 | 22.3 | 23.2 | 42.3 | 90.8 |
| swin_t | baseline | 41.7 | 6.8 | 18.8 | 22.8 | 25.7 | 24.1 |
| swin_t | aug | 37.4 | 4.0 | 19.0 | 10.2 | 26.8 | 29.5 |
| swin_t | aug + bg | 14.6 | 4.9 | 19.1 | 12.0 | 30.3 | 31.0 |
<!-- END:changed -->

- Augmentation costs clean top-1: 1.5 to 5.5 points with rotation and colour jitter, and 4 to 11 points with backgrounds added. B-CNN loses the most.
- Orientation and lighting robustness improve in all four models.
- Generated backgrounds cut background-driven prediction changes by 44 to 69% compared with aug alone in all four models, but slightly worsen lighting, orientation and quality results.
- In all four models, training with generated backgrounds moved more Grad-CAM heat onto the feather (3.6 to 8.9 points over baseline). The shift is modest, and the feather masks behind these results sometimes miss downy parts.
- No noise type was used in training, and augmentation does not solve noise. Swin-T is far more noise-tolerant than the others.
- Swin-T with backgrounds has the highest mean top-1 over all changes (81.0%). The ResNet-50 baseline remains the most accurate on clean images (97.86%).

```bash
python generate.py backgrounds --n 300
python generate.py masks
python train.py --models resnet50 efficientnet_b0 --train-csv data/train_top_100_species.csv \
  --out outputs_aug_bg --img-size 224 --epochs 20 --warmup-epochs 5 \
  --augment rotate brightness contrast saturation hue --bg-dir generated/backgrounds
python robustness.py --out outputs_aug_bg --extra
python compare_runs.py --runs outputs_top100 outputs_top100_pad outputs_aug outputs_aug_bg
python report_tables.py
```

Omit `--bg-dir` and use `--out outputs_aug` for the aug setup. `--augment` also accepts `gaussian saltpepper blur jpeg downscale`. Augmentation does not support `_fusion` models. Interpretation, limits and next steps are in the [augmentation report](docs/augmentation_report.md).

## Padding ablation

`--padding` keeps the aspect ratio and pads with white instead of stretching to a square. Top-1 fell by 0.9 to 2.3 points across all eight models (exact McNemar, Holm-corrected p <= 0.01), so stretching remains the main setting. Use the flag for training, testing and `interpret.py` alike, with a separate `--out`:

```bash
python train.py --models $MODELS --train-csv data/train_top_100_species.csv \
  --out outputs_top100_pad --img-size 224 --epochs 20 --warmup-epochs 5 --padding
python test.py --models $MODELS --test-csv data/test_top_100_species.csv \
  --out outputs_top100_pad --img-size 224 --padding
python interpret.py --out outputs_top100_pad --padding
python compare_padding.py
```

## Models

| Name (`--models`) | Description |
|---|---|
| `bcnn` | VGG16 with symmetric bilinear pooling |
| `resnet50` | ResNet-50 |
| `efficientnet_b0` | EfficientNet-B0 |
| `swin_t` | Swin Transformer Tiny |
| `<name>_fusion` | The same backbone plus the handcrafted descriptor |

All backbones start from ImageNet weights.

## Handcrafted features

`feature_extractor.py` pads each image to a white square and computes a 27,245-dimensional descriptor at 224 px:

| Block | Content | Dimensions |
|---|---|---|
| Colour | HSV histograms | 32 |
| Texture | LBP histogram and GLCM statistics | 28 |
| Shape | HOG, mask geometry, contour profile and Fourier descriptors | 26,303 |
| Spatial | Colour and LBP histograms on 1x1, 2x2 and 4x4 grids | 882 |

Each block is L2-normalised and weighted, then the blocks are concatenated. Fusion models join this vector to the image features before the linear classifier.

`train.py` extracts the features automatically and caches them in `<out>/features/handcrafted/`. The cache is not checked against `--img-size`, so pass `--force-extract` after changing the image size or the extractor. `test.py` extracts test features into `<out>/features/handcrafted_test/`.

## Project layout

```
.
├── data/                  CSV splits (all, top-100, top-50 species)
├── images/                images/<order>/<species>/<image>.jpg
├── models/                one file per model, imported automatically
├── registry.py            @register("name"), build_model, resolve_names
├── data.py                CSV reading, datasets, transforms
├── feature_extractor.py   handcrafted descriptor
├── extract_features.py    batch extraction to features.npy + metadata.csv
├── train.py               weights, history, training time
├── test.py                predictions, top-1/top-5, inference time
├── metrics.py             macro-F1, precision, recall
├── visualization.py       per-model and comparison figures
├── interpret.py           Grad-CAM, top-activating channels, deletion test
├── robustness.py          prediction changes under controlled image changes
├── compare_padding.py     McNemar tests for padding and fusion
├── augment.py             optional training augmentation
├── corruptions.py         noise and quality changes
├── generate.py            generated backgrounds and feather masks
├── attention_on_feather.py  Grad-CAM heat inside the feather mask
├── compare_runs.py        merges results of all runs
├── report_tables.py       refills the tables in README and report
├── comparison/            master.csv, overview.csv
├── docs/                  reports
├── check_duplicates.py    train/test duplicate check (top-100 split)
└── outputs_<split>/       one folder per experiment

```

## Setup

```bash
pip install -r requirements.txt
```

Pretrained weights are downloaded on first use. A CUDA GPU is strongly recommended; our runs used a 4 GB laptop RTX 3050.

## Usage

Use a separate `--out` folder per split, and the same `--out`, `--image-root` and `--img-size` for training and testing. Pass `--img-size 224` to reproduce our results (the scripts default to 448).

```bash
MODELS="bcnn bcnn_fusion resnet50 resnet50_fusion efficientnet_b0 efficientnet_b0_fusion swin_t swin_t_fusion"

# 1. Train
python train.py --models $MODELS --train-csv data/train_top_100_species.csv \
  --image-root images --out outputs_top100 --img-size 224 --batch-size 16 \
  --epochs 20 --warmup-epochs 5

# 2. Test
python test.py --models $MODELS --test-csv data/test_top_100_species.csv \
  --image-root images --out outputs_top100 --img-size 224 --batch-size 16

# 3. Metrics and figures
python metrics.py --out outputs_top100
python visualization.py --out outputs_top100 --image-root images
```

To repeat the train/test duplicate check, run this from the repository root:

```bash
python check_duplicates.py
```

The commands use bash syntax. In PowerShell, write the model names directly after `--models` and put each command on one line.

- `--models all` selects every registered model. A failed model is logged and the others continue, so search the log for `FAILED`.
- `metrics.py --models ...` overwrites `metrics.csv` with only the models listed; omit `--models` to include all.
- `visualization.py --only compare` draws only the comparison figures. `--font-scale 1.2` enlarges text.

### Outputs

| Path under `outputs_<split>/` | Content |
|---|---|
| `weights/<model>/` | `best.pt`, `last.pt`, `history.csv` |
| `results/` | predictions per model, `summary.csv`, `metrics.csv` |
| `timer/<model>/` | training and test times |
| `figures/compare/` | figures comparing all models, pairwise tests |
| `figures/<model>/` | curves, confusion matrix, per-species and per-order accuracy, calibration, errors |
| `explain/` | Grad-CAM cases, channel galleries, deletion test |
| `robustness/` | predictions per condition, `summary.csv`, `summary_extra.csv` (with `--extra`), `preview.png` |

## Adding a new model

1. Create `models/<name>.py`.
2. Define an `nn.Module` and register a builder:

```python
from registry import register

@register("mynet")
def build_mynet(num_classes, pretrained=True, **_):
    return MyNet(num_classes, pretrained)
```

3. Run `python train.py --models mynet ...`.

Optional class attributes and methods: `hparams` (learning rates and weight decay), `set_backbone_trainable(flag)` (frozen-backbone warm-up), and `uses_handcrafted = True`. A model with `uses_handcrafted` must accept `handcrafted_dim` in its builder and take `forward(x, handcrafted)`.

## Roadmap

- [x] Data pipeline and modular framework
- [x] Four backbones and their fusion variants, benchmarked on top-100
- [ ] Specimen-grouped train/validation/test split
- [ ] Repeat with several seeds
- [ ] Ablation of the handcrafted feature blocks
- [ ] FLOPs and end-to-end inference time
- [x] Rotation and colour-jitter augmentation (four backbones)
- [x] Generated-background augmentation (four backbones)
- [x] Interpretability of the augmented models
- [ ] All-species experiments
- [x] Interpretability (Grad-CAM, top-activating channels)
- [x] Padding ablation
- [x] Robustness to lighting, colour, orientation and background changes
- [ ] Diffusion-based invariance training and counterfactuals
- [ ] Demo web app

## Team

Truong Hoang Bach (V202300999), Tran Minh Khang (V202301067), Tran Thi Quynh Anh (V202301170).
