# Richer training data: progress report

Top-100 split, 224 px, 20 epochs (5 warm-up), seed 42, 2,988 test images. Status on 2 January 2027: all four backbones are trained and tested in the three setups. The augmented runs also have an interpretability analysis.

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

## Significance tests

`mcnemar_runs.py` runs exact McNemar tests on the same test images, with Holm correction (clean: one family of 12 tests; robustness: one family per model and pair over 30 conditions). Output: `comparison/mcnemar_runs.csv`.

- **Every clean-accuracy loss is significant** (all 12 model and pair tests, corrected p < 0.0001), including aug + bg against aug. The drops are not chance. They are one-seed results, so this does not show they would repeat with another seed.
- **Background gains are significant everywhere.** Compared with aug alone, aug + bg improves all 16 background tests (4 models x 4 backgrounds).
- **Against the baseline, aug** significantly improves 16 of 32 orientation tests and 11 of 16 lighting tests, and makes 7 orientation and 1 lighting test worse. Colour and noise are mixed (11 better and 12 worse for colour, 6 better and 9 worse for noise).
- **The price of aug + bg is also significant.** Against aug alone, it is significantly worse on all 16 lighting tests, all 12 quality tests and 30 of 32 orientation tests. Colour is mostly worse (19 of 28) and noise is mixed.

Counts are over model x condition tests, which are not independent, so read them as a pattern rather than as separate findings.

## Mask check

`rate_masks.py`: 50 random masks rated by eye by one person (strict rating) for each split. Tiles show the image with the mask outline and the feather cut out on green. `c` (cut off) is any real missing part of the feather, not graded by severity.

| Rating | Training masks (used by aug + bg) | Test masks (used by background tests and attention) |
|---|---|---|
| good | 26 | 26 |
| minor | 8 | 1 |
| cut off | 13 (26%, 95% CI 16 to 40) | 19 (38%, 95% CI 26 to 52) |
| extra | 3 (6%) | 4 (8%) |
| usable (good + minor) | 34 (68%) | 27 (54%) |

- **Cut-off masks are common, and more so on the test images.** The rater describes most of the cut-offs as mild and the extras as almost always harmless, but severity was not recorded.
- **Cut-off masks are smaller** (mean area 38% of the image in training, 43% in test, against 52 to 55% for good masks), as expected.
- **Ducks, geese, waders and gulls appear often** among the cut-off masks (for example *Haematopus*, *Pluvialis*, *Aix*), which suggests downy feathers are the weak point. This is an impression from 32 masks, not a tested pattern.
- **Effect on results is unknown.** A cut-off mask means the outside part of a feather is swapped for a new background in training, and counted as background in the background tests and in the attention measure. This can change the aug + bg result in either direction.

## Limits

- One seed. McNemar tests cover test-image sampling, not training variability.
- 26% of training masks and 38% of test masks were rated as cutting off part of the feather (one strict rater, no severity grade).
- The cause of the clean-accuracy drop is not established. Possible causes: the baseline relies on background or specimen-sheet cues, 20 epochs are too few for the harder data, or mask errors cut off parts of feathers.
- Training and the background tests use the same U2-Net masking.
- Background tests cover only images with a usable mask.
- Averages over changes depend on which changes and strengths we chose.
- U2-Net masks can drop downy barbs. The same method is used to train aug + bg, to test backgrounds and to measure attention, which may favour that setup. Grad-CAM maps are coarse.
- `_fusion` models are excluded because their handcrafted features come from clean images.

## Next steps

- [x] Train and test B-CNN and Swin-T in both augmented setups
- [x] Grad-CAM, deletion test and heat-on-feather measure on augmented runs
- [x] Check the mask outlines and heatmaps on the example images
- [x] Rate 50 training and 50 test masks
- [ ] Grade the cut-off masks as mild or severe; if many are severe, improve the masks (for example a larger mask model), retrain aug + bg and rerun the background and attention tests
- [x] McNemar tests between setups
- [ ] Compare training and validation curves in `history.csv`, then try `--bg-prob 0.25`, to explain the clean drop
- [ ] Optionally train with noise, and report those tests as seen

## Interpretability of augmented runs

Question: did training on generated backgrounds move the model's attention onto the feather?

### Heat on the feather

`attention_on_feather.py` measures the share of Grad-CAM heat (predicted class) inside the U2-Net feather mask, on the same 500 random test images for all 12 runs. The feather covers 50.3% of these images on average. **Lift** is the share of heat on the feather minus that area, so 0 means no better than spreading heat evenly. Values are percentage points, with 95% bootstrap intervals for the paired change.

| Model | baseline | aug | aug + bg | aug − baseline | aug + bg − baseline |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | 8.2 | 7.0 | 13.7 | -1.2 (-1.5 to -0.8) | +5.5 (+5.0 to +5.9) |
| Swin-T | 4.8 | 5.6 | 9.2 | +0.8 (+0.5 to +1.1) | +4.4 (+4.1 to +4.8) |
| B-CNN | 7.5 | 9.8 | 16.5 | +2.2 (+1.4 to +3.0) | +8.9 (+8.0 to +9.9) |
| EfficientNet-B0 | 20.1 | 17.5 | 23.6 | -2.6 (-3.0 to -2.1) | +3.6 (+3.1 to +4.1) |

Share of heat on the feather (%):

| Model | baseline | aug | aug + bg |
| --- | --- | --- | --- |
| ResNet-50 | 58.5 | 57.3 | 63.9 |
| Swin-T | 55.1 | 55.9 | 59.5 |
| B-CNN | 57.8 | 60.0 | 66.7 |
| EfficientNet-B0 | 70.3 | 67.8 | 73.9 |

- **Backgrounds moved attention toward the feather in all four models**, by 3.6 to 8.9 points over baseline. All four intervals are above zero, and they stay so on the images that every run classified correctly.
- **Rotation and colour jitter alone did not do this consistently.** Lift rose slightly for Swin-T and B-CNN and fell slightly for ResNet-50 and EfficientNet-B0.
- **The hottest 20% of pixels agrees.** With aug + bg, the share of these on the feather rose by 3 to 12 points. The single hottest pixel improved clearly only for Swin-T and B-CNN.
- **The shift is modest.** With aug + bg, 26 to 41% of the heat still falls outside the mask. This overstates the heat off the feather, because the masks miss some feather parts (see below).
- **Lift does not predict background robustness across models.** The EfficientNet-B0 baseline had the highest lift of any baseline, yet was the most sensitive to background changes. Compare setups within a model only.

Together with the background test (predictions changed fall sharply with aug + bg), this is consistent with the models relying less on the background. It does not prove that this shift causes the robustness gain.

### What the example figures show

These are observations on the six random images in `comparison/attention/figure_*.png`, not measurements.

- **The masks are not reliable everywhere.** On *Polyplectron schleiermacheri* the mask keeps only the patterned tip and drops the downy base and shaft. On *Aix sponsa* it drops much of the downy barbs. Neighbouring feathers in other images count as background.
- **This affects more than the attention measure.** Background replacement in aug + bg training and in the background tests uses the same U2-Net method, so parts outside the mask are replaced. aug + bg may have learned to rely less on down, and the background test may favour it. This could also explain part of its clean-accuracy drop. None of this has been measured.
- **Most heatmaps change little between setups.** For *Anser fabalis*, for example, ResNet-50 and EfficientNet-B0 look at the same shaft region in all three.
- **More heat inside the mask is not always better.** On *Dendrocopos major*, ResNet-50 and EfficientNet-B0 with aug + bg move from the quill base to the vane, and both then predict wrongly.
- **Maps differ in quality by model.** Swin-T maps are broad and reach the image corners, and B-CNN maps are scattered. Small lift differences for these models deserve less weight.

### Case images from `interpret.py`

From `explain/cases_*.png`. The six correct cases are the same images in both augmented runs. The mistake cases are chosen per run.

- **ResNet-50 moves from the feather base to the vane with aug + bg** on three of the six correct cases (*Circus aeruginosus*, *Caprimulgus climacurus*, *Phasianus colchicus*). On the pheasant it moves from the down to the orange tip. This fits the concern that the masks cut off down, but does not prove it.
- **EfficientNet-B0 changes little**, and B-CNN stays scattered.
- **One clear background error is fixed.** On an *Accipiter gentilis* photo on blue (`..._00287.jpg`), ResNet-50 predicts *Chordeiles minor* in the baseline (0.46) and in aug (0.97), with the aug heat on the background. With aug + bg it is no longer a mistake. This is a single example.
- **Some mistakes persist in all three setups.** ResNet-50 misses `mergus_merganser_00029` (always as *Melanitta nigra*) and `phoenicurus_ochruros_00087` every time. Their labels are worth checking by eye.
- ***Aythya marila* is still confused with *A. fuligula*** by ResNet-50 (3, 2 and 3 of 26 test images in baseline, aug and aug + bg).

### Deletion test

Drop in predicted-class probability when the hottest 20% of the Grad-CAM map is hidden, compared with hiding a shifted region (hot / shifted), on 200 images.

| Model | baseline | aug | aug + bg |
| --- | --- | --- | --- |
| ResNet-50 | 0.457 / 0.127 | 0.370 / 0.064 | 0.434 / 0.057 |
| Swin-T | 0.214 / 0.074 | 0.183 / 0.034 | 0.196 / 0.041 |
| B-CNN | 0.589 / 0.335 | 0.476 / 0.203 | 0.424 / 0.108 |
| EfficientNet-B0 | 0.930 / 0.912 | 0.281 / 0.028 | 0.323 / 0.025 |

The hot region matters more than the shifted one in every augmented run. EfficientNet-B0 changes most: its baseline heatmaps could not be validated (0.930 against 0.912), and the augmented ones can. This test shows that the heatmaps mark regions the model relies on, not that those regions are on the feather.

## Rebuilding the tables

```powershell
python compare_runs.py --runs outputs_top100 outputs_top100_pad outputs_aug outputs_aug_bg
python report_tables.py
python attention_on_feather.py
```

`compare_runs.py` also collects the Grad-CAM values into `comparison/overview.csv`. The interpretability tables above are filled by hand.
