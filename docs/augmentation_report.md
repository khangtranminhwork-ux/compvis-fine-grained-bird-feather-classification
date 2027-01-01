# Richer training data: progress report

Top-100 split, 224 px, 20 epochs (5 warm-up), seed 42, 2,988 test images. Status on 2 January 2027: all four backbones are trained and tested in the three setups. Interpretability of the augmented runs is pending.

## What was added and changed

| File | Change |
|---|---|
| `augment.py` (new) | Optional training augmentation: rotation, colour jitter, noise types, background replacement |
| `corruptions.py` (new) | Noise and image-quality functions shared by training and testing |
| `generate.py` (new) | Stable Diffusion 1.5 backgrounds and U2-Net feather masks |
| `compare_runs.py` (new) | Merges all run results into `comparison/master.csv` and `overview.csv` |
| `report_tables.py` (new) | Refills the tables in this report and the README |
| `train.py` | New `--augment` and `--bg-dir` options; unchanged without them |
| `robustness.py` | `--extra` adds 4 noise and 3 quality conditions (31 rows including clean) |

Setups compared:

- **baseline** (`outputs_top100`): random crop and horizontal flip.
- **aug** (`outputs_aug`): plus rotation (±30°), brightness, contrast, saturation (0.25) and hue (0.03).
- **aug + bg** (`outputs_aug_bg`): plus a generated background behind the feather, on half of the images.

No noise type was used in training, so the noise and quality tests are unseen. Training settings are saved in `weights/<model>/aug_config.json`.

**Difference from the proposal (G1).** We use a pretrained diffusion model to make backgrounds only. There is no diffusion fine-tuning, no noising and denoising of feathers, and no consistency loss. This keeps feather pixels, and so the species label, intact apart from mask errors.

## Results

### Clean accuracy and cost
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

### Predictions changed (%), lower is better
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

### Top-1 on changed images (%), higher is better
<!-- BEGIN:top1 -->
| Model | Training | Background | Lighting | Colour | Orientation | Quality | Noise |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | baseline | 51.5 | 86.3 | 74.6 | 64.6 | 77.3 | 11.6 |
| resnet50 | aug | 57.4 | 94.8 | 76.9 | 88.4 | 79.2 | 18.4 |
| resnet50 | aug + bg | 84.2 | 91.9 | 80.0 | 84.5 | 74.8 | 23.6 |
| efficientnet_b0 | baseline | 32.8 | 83.5 | 80.8 | 43.2 | 67.2 | 27.7 |
| efficientnet_b0 | aug | 64.9 | 92.3 | 81.6 | 86.2 | 76.4 | 30.6 |
| efficientnet_b0 | aug + bg | 78.3 | 88.8 | 80.1 | 81.9 | 72.5 | 27.2 |
| bcnn | baseline | 53.1 | 81.9 | 80.9 | 60.7 | 65.0 | 12.7 |
| bcnn | aug | 55.7 | 87.0 | 76.8 | 79.5 | 60.2 | 11.4 |
| bcnn | aug + bg | 71.5 | 80.8 | 71.0 | 72.8 | 53.4 | 8.9 |
| swin_t | baseline | 57.9 | 92.1 | 80.4 | 76.8 | 73.8 | 75.5 |
| swin_t | aug | 62.2 | 93.6 | 79.4 | 90.0 | 72.5 | 69.5 |
| swin_t | aug + bg | 84.1 | 91.4 | 78.7 | 87.3 | 68.7 | 68.0 |
<!-- END:top1 -->

## Interpretation

**Every model loses clean accuracy.** The loss in points, against the baseline:

| Model | aug | aug + bg |
|---|---|---|
| ResNet-50 | 1.5 | 4.3 |
| EfficientNet-B0 | 2.0 | 5.5 |
| Swin-T | 2.1 | 4.1 |
| B-CNN | 5.5 | 11.2 |

**Augmentation improves average robustness, by very different amounts.** Mean top-1 over the 30 changes rises most for EfficientNet-B0 (56.3 to 74.7) and ResNet-50 (62.3 to 72.2, or 75.3 with backgrounds). Swin-T started highest and gains less (76.7 to 79.8, or 81.0). B-CNN gains little (61.3 to 65.7, or 62.8).

**Orientation and lighting are the clearest gains, in all four models.** With aug, predictions changed by orientation fall from 23–56% to 10–18%, and by lighting from 7–16% to 4–7%.

**Generated backgrounds work in all four models.** Compared with aug alone:

| Background tests | Predictions changed (%) | Top-1 (%) |
|---|---|---|
| ResNet-50 | 42.0 → 13.2 | 57.4 → 84.2 |
| EfficientNet-B0 | 33.8 → 18.8 | 64.9 → 78.3 |
| Swin-T | 37.4 → 14.6 | 62.2 → 84.1 |
| B-CNN | 41.6 → 20.3 | 55.7 → 71.5 |

Plain black, grey, white and wood backgrounds were not in the generation prompts, so this is transfer to backgrounds not trained on.

**Backgrounds have a price elsewhere.** Against aug alone, clean top-1 drops by a further 2 to 6 points, and lighting, orientation and quality results get slightly worse in all four models.

**Augmentation without noise does not solve noise.** ResNet-50 improves a little, while Swin-T and B-CNN get worse. Swin-T remains far ahead (68–76% top-1 on noisy images, against at most 31% for the others), although no run was trained on noise.

**Quality changes (blur, JPEG, downscaling) do not improve consistently.** Only EfficientNet-B0 gains clearly.

**B-CNN responds worst.** It loses the most clean accuracy, gets worse on colour, quality and noise, and its calibration error stays high (14–16%). We have not established why. Underfitting under the harder data is one possibility.

**Noise drives much of Swin-T's lead.** Without the 4 noise conditions, ResNet-50 and Swin-T with aug + bg are about equal (roughly 83% mean top-1).

### Which model to use

| Priority | Choice | Clean top-1 (%) | Mean top-1 over changes (%) |
|---|---|---|---|
| Clean, well-framed feathers | ResNet-50 baseline | 97.86 | 62.3 |
| Balance of accuracy and robustness | ResNet-50 aug | 96.39 | 72.2 |
| Varied photos, as in the planned app | Swin-T aug + bg | 92.94 | 81.0 |

## Limits

- One seed and no significance test between setups.
- The cause of the clean-accuracy drop is not established. Possible causes: the baseline relies on background or specimen-sheet cues, 20 epochs are too few for the harder data, or mask errors cut off parts of feathers.
- Training and the background tests use the same U2-Net masking.
- Background tests cover only images with a usable mask.
- Averages over changes depend on which changes and strengths we chose.
- `_fusion` models are excluded because their handcrafted features come from clean images.

## Next steps

- [x] Train and test B-CNN and Swin-T in both augmented setups
- [ ] Grad-CAM on augmented runs
- [ ] McNemar tests between setups
- [ ] Compare training and validation curves in `history.csv`, then try `--bg-prob 0.25`, to explain the clean drop
- [ ] Optionally train with noise, and report those tests as seen

## Interpretability of augmented runs (pending)

Question: did training on generated backgrounds move the model's attention onto the feather?

Deletion test: drop in predicted-class probability when the hottest 20% of the Grad-CAM map is hidden, compared with hiding a shifted region (hot / shifted).

| Model | baseline | aug | aug + bg |
|---|---|---|---|
| ResNet-50 | 0.457 / 0.127 | TBD | TBD |
| Swin-T | 0.214 / 0.074 | TBD | TBD |
| B-CNN | 0.589 / 0.335 | TBD | TBD |
| EfficientNet-B0 | 0.930 / 0.912 | TBD | TBD |

Run all four models in one command, because `explain/summary.csv` is overwritten each time:

```powershell
python interpret.py --models resnet50 bcnn efficientnet_b0 swin_t --out outputs_aug
python interpret.py --models resnet50 bcnn efficientnet_b0 swin_t --out outputs_aug_bg
```

By default the example species are the 5 with the lowest recall for the first model, so they can differ between runs. To compare heatmaps side by side, pass the species used in the baseline run with `--species`.

A higher drop alone does not show that attention is on the feather. Check the hot-to-shifted gap and look at the heatmap cases.

## Rebuilding the tables

```powershell
python compare_runs.py --runs outputs_top100 outputs_top100_pad outputs_aug outputs_aug_bg
python report_tables.py
```

`compare_runs.py` also collects the Grad-CAM values into `comparison/overview.csv`. Fill the deletion-test table above by hand.
