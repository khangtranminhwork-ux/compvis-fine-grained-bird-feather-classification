"""Does Grad-CAM heat fall on the feather? Compares the same test images across runs.

  python attention_on_feather.py --limit 20          # quick trial
  python attention_on_feather.py                     # 500 images, 4 models, 3 runs

Writes to comparison/attention/:
  summary.csv          one row per model x run
  paired.csv           change against the baseline run, with 95% intervals
  per_image.csv        every measurement
  figure_<model>.png   same images in every run (cyan line = feather mask)

Finished model/run pairs are cached, so the script can be stopped and rerun.
"""
import argparse
import hashlib
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

import robustness
from data import FeatherDataset, get_transforms, load_class_map, read_csv
from interpret import cam_layer, grad_cam, load_model

METRICS = ["inside", "lift", "hot_inside", "peak_inside"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", nargs="+",
                   default=["outputs_top100", "outputs_aug", "outputs_aug_bg"],
                   help="the first run is the baseline")
    p.add_argument("--models", nargs="+",
                   default=["resnet50", "swin_t", "bcnn", "efficientnet_b0"])
    p.add_argument("--test-csv", default="data/test_top_100_species.csv")
    p.add_argument("--image-root", default="images")
    p.add_argument("--mask-dir", default=os.path.join("outputs_top100",
                                                      f"robustness_masks_{robustness.MASK_MODEL}"))
    p.add_argument("--dest", default=os.path.join("comparison", "attention"))
    p.add_argument("--limit", type=int, default=500, help="images to measure; 0 means all")
    p.add_argument("--n-cases", type=int, default=6, help="images shown in the figures")
    p.add_argument("--target", choices=["pred", "true"], default="pred",
                   help="class explained by Grad-CAM")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    return p.parse_args()


def is_padded(run):
    return os.path.basename(os.path.normpath(run)).endswith("_pad")


def input_mask(mask, size, padding):
    """Resize the feather mask exactly as the image is resized for the model."""
    if padding:
        mask = ImageOps.pad(mask, (size, size), color=0, centering=(0.5, 0.5))
    else:
        mask = mask.resize((size, size), Image.BILINEAR)
    return np.asarray(mask) > 127


def measure(cam, mask):
    """inside: share of all heat on the feather. area: share of the image that is feather.
    lift = inside - area, so 0 means no better than spreading heat evenly."""
    inside = float((cam * mask).sum() / cam.sum())
    hot = np.argsort(cam.ravel())[-cam.size // 5:]
    return dict(inside=inside, area=float(mask.mean()), lift=inside - float(mask.mean()),
                hot_inside=float(mask.ravel()[hot].mean()),
                peak_inside=float(mask.ravel()[cam.argmax()]))


def choose_images(df, args):
    """Random images with a usable mask. The same list is used for every run and model."""
    order = np.random.default_rng(42).permutation(len(df))
    wanted = args.limit or len(df)
    chosen, masks = [], []
    print("Preparing feather masks")
    for i in order:
        with Image.open(os.path.join(args.image_root, df["path"].iloc[i])) as opened:
            mask = robustness.foreground(opened.convert("RGB"))
        if mask is not None:
            chosen.append(int(i))
            masks.append(mask)
            if len(chosen) == wanted:
                break
    if not chosen:
        raise SystemExit("No image had a usable mask")
    print(f"{len(chosen)} images selected")
    return df.iloc[chosen].reset_index(drop=True), masks


def run_pair(run, name, df, masks, args, device):
    """Measure one model of one run, or load it from the cache."""
    weights = os.path.join(run, "weights", name, "best.pt")
    if not os.path.exists(weights):
        print(f"[{run}/{name}] no weights, skipping")
        return None
    settings = f"{df['path'].tolist()}|{args.target}|{args.img_size}|{args.n_cases}|{os.path.getmtime(weights)}"
    key = hashlib.md5(settings.encode()).hexdigest()[:10]
    stem = os.path.join(args.dest, "cache", f"{os.path.basename(os.path.normpath(run))}__{name}__{key}")
    if os.path.exists(stem + ".csv") and os.path.exists(stem + ".npz"):
        print(f"[{run}/{name}] cached")
        return pd.read_csv(stem + ".csv"), np.load(stem + ".npz")

    cmap = load_class_map(os.path.join(run, "classes.json"))
    padding = is_padded(run)
    ds = FeatherDataset(df, args.image_root, cmap, get_transforms(args.img_size, False, padding))
    model, dim = load_model(name, len(cmap), argparse.Namespace(out=run), device)
    if dim:
        raise SystemExit("Fusion models are not supported")
    layer = cam_layer(name, model)
    rows, cams = [], {}
    print(f"[{run}/{name}] Grad-CAM on {len(ds)} images")
    for i in range(len(ds)):
        x, label = ds[i]
        x = x[None].to(device)
        with torch.no_grad():
            pred = int(model(x).float().softmax(1)[0].argmax())
        cam, _ = grad_cam(model, layer, x, None, pred if args.target == "pred" else label)
        row = dict(run=os.path.basename(os.path.normpath(run)), model=name,
                   path=df["path"].iloc[i], correct=pred == label)
        if cam.sum() > 0:  # an empty map has no location to score
            row.update(measure(cam, input_mask(masks[i], args.img_size, padding)))
        rows.append(row)
        if i < args.n_cases:
            cams[str(i)] = cam
    table = pd.DataFrame(rows).reindex(columns=["run", "model", "path", "correct", "area"] + METRICS)
    np.savez_compressed(stem + ".npz", **cams)
    table.to_csv(stem + ".csv", index=False)  # written last: marks the pair as finished
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return table, cams


def summarise(per_image, baseline):
    rng = np.random.default_rng(0)
    summary, paired = [], []
    for model, part in per_image.groupby("model", sort=False):
        runs = list(part["run"].unique())
        right = part.pivot(index="path", columns="run", values="correct").astype(bool)
        all_correct = right.index[right.all(axis=1)]
        for run in runs:
            own = part[part["run"] == run]
            same = own[own["path"].isin(all_correct)]
            row = dict(model=model, run=run, n=int(own["inside"].notna().sum()),
                       top1=own["correct"].mean(), area=own["area"].mean())
            row.update({m: own[m].mean() for m in METRICS})
            row.update(n_all_correct=len(same), lift_all_correct=same["lift"].mean())
            summary.append(row)
        if baseline not in runs:
            continue
        for metric in METRICS:
            wide = part.pivot(index="path", columns="run", values=metric)
            for run in runs:
                if run == baseline:
                    continue
                for subset, table in (("all images", wide),
                                      ("correct in every run", wide[wide.index.isin(all_correct)])):
                    diff = (table[run] - table[baseline]).dropna().to_numpy()
                    if not len(diff):
                        continue
                    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
                    low, high = np.percentile(boot, [2.5, 97.5])
                    paired.append(dict(model=model, run=run, metric=metric, subset=subset,
                                       n=len(diff), change=diff.mean(), ci_low=low, ci_high=high))
    return pd.DataFrame(summary), pd.DataFrame(paired)


def figure(model, results, df, masks, args, path):
    """results: {run: (table, cams)}. Rows: images. Columns: original, then each run."""
    n = min(args.n_cases, len(df))
    fig, axes = plt.subplots(n, 1 + len(results), squeeze=False,
                             figsize=(2.4 * (1 + len(results)), 2.6 * n))
    for r in range(n):
        with Image.open(os.path.join(args.image_root, df["path"].iloc[r])) as opened:
            raw = opened.convert("RGB")
        for c, run in enumerate([None] + list(results)):
            padding = run is not None and is_padded(run)
            img = (ImageOps.pad(raw, (args.img_size,) * 2, color="white") if padding
                   else raw.resize((args.img_size,) * 2))
            ax = axes[r, c]
            ax.imshow(img)
            mask = input_mask(masks[r], args.img_size, padding)
            if mask.any() and not mask.all():
                ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
            if run is None:
                title = f"{df['label'].iloc[r]}\nfeather {mask.mean():.0%} of image"
            else:
                table, cams = results[run]
                row = table.iloc[r]
                ax.imshow(cams[str(r)], cmap="jet", alpha=0.45, vmin=0, vmax=1)
                share = "no heat" if pd.isna(row["inside"]) else f"{row['inside']:.0%} on feather"
                verdict = "correct" if row["correct"] else "wrong"
                title = f"{os.path.basename(os.path.normpath(run))}\n{share}, {verdict}"
            ax.set_title(title, fontsize=14)
            ax.axis("off")
    fig.suptitle(f"{model}: where the heat falls", y=0.99, fontsize=18)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

def main():
    args = get_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.dest, "cache"), exist_ok=True)
    os.makedirs(args.mask_dir, exist_ok=True)
    robustness.MASK_DIR = args.mask_dir

    maps = [load_class_map(os.path.join(r, "classes.json")) for r in args.runs]
    if any(m != maps[0] for m in maps):
        raise SystemExit("The runs have different classes.json files and cannot be compared")
    df = read_csv(args.test_csv, args.image_root, args.file_col, args.label_col)
    df, masks = choose_images(df, args)

    tables = []
    for name in args.models:
        results = {}
        for run in args.runs:
            done = run_pair(run, name, df, masks, args, device)
            if done is not None:
                results[run] = done
                tables.append(done[0])
        if results:
            figure(name, results, df, masks, args, os.path.join(args.dest, f"figure_{name}.png"))
    if not tables:
        raise SystemExit("No weights found in any run")

    per_image = pd.concat(tables, ignore_index=True)
    per_image["correct"] = per_image["correct"].astype(bool)
    summary, paired = summarise(per_image, os.path.basename(os.path.normpath(args.runs[0])))
    per_image.to_csv(os.path.join(args.dest, "per_image.csv"), index=False)
    summary.to_csv(os.path.join(args.dest, "summary.csv"), index=False)
    paired.to_csv(os.path.join(args.dest, "paired.csv"), index=False)
    print(summary.round(3).to_string(index=False))
    print(f"Saved to {args.dest}")


if __name__ == "__main__":
    main()
