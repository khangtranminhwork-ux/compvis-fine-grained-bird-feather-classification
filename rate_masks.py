"""Rate feather masks by eye, to see how often the U2-Net masks cut off parts of a feather.

  python rate_masks.py sheet                 # 1. make 5 sheets of 10 masks (training images)
  python rate_masks.py rate                  # 2. look at each sheet, type one letter per mask
  python rate_masks.py summary               # 3. counts, intervals, list of bad masks

  python rate_masks.py sheet --split test    # the test images used by attention_on_feather.py
Files go to comparison/mask_rating/<split>/. Every step can be stopped and resumed.

Each tile shows the image with the mask outline (cyan) and, next to it, the feather cut out on green.
Letters:  g good       the cutout is the whole feather
          m minor      tiny misses at edges, a few stray pixels
          c cut off    a real part of the feather is missing (down, barbs, shaft, tip)
          x extra      other feathers, labels or background are included
          b both       both c and x, or the mask is plainly wrong
          ?  unclear   cannot tell
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

CODES = dict(g="good", m="minor", c="cut off", x="extra", b="both", **{"?": "unclear"})
PER_SHEET = 10


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("task", choices=["sheet", "rate", "summary"])
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dest", default=os.path.join("comparison", "mask_rating"))
    p.add_argument("--image-root", default="images")
    p.add_argument("--train-csv", default="data/train_top_100_species.csv")
    p.add_argument("--test-csv", default="data/test_top_100_species.csv")
    p.add_argument("--mask-dir", default="generated/masks", help="train masks made by generate.py")
    p.add_argument("--test-mask-dir", default=os.path.join("outputs_top100", "robustness_masks_u2net"))
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    return p.parse_args()


def train_sample(args, folder):
    """Random training images that have a mask, plus the share of images that got none."""
    from data import read_csv
    df = read_csv(args.train_csv, args.image_root, args.file_col, args.label_col)
    mask_path = lambda p: os.path.join(args.mask_dir, p + ".png")
    has = df["path"].map(lambda p: os.path.exists(mask_path(p)))
    print(f"{has.sum()} of {len(df)} training images have a mask ({100 * (1 - has.mean()):.1f}% were "
          "rejected as unusable and keep their own background in training)")
    pool = df[has]
    pick = pool.iloc[np.random.default_rng(args.seed).permutation(len(pool))[:args.n]]
    return [(r.path, r.label, mask_path(r.path)) for r in pick.itertuples()], has.mean()


def test_sample(args, folder):
    """First N images of the random order that attention_on_feather.py uses."""
    import robustness
    from data import read_csv
    robustness.MASK_DIR = args.test_mask_dir
    os.makedirs(robustness.MASK_DIR, exist_ok=True)
    df = read_csv(args.test_csv, args.image_root, args.file_col, args.label_col)
    out = []
    for i in np.random.default_rng(42).permutation(len(df)):
        path = os.path.join(args.image_root, df["path"].iloc[i])
        with Image.open(path) as opened:
            mask = robustness.foreground(opened.convert("RGB"))
        if mask is None:
            continue
        cached = os.path.join(folder, "masks", f"{len(out):03d}.png")
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        mask.save(cached)
        out.append((df["path"].iloc[i], df["label"].iloc[i], cached))
        if len(out) == args.n:
            break
    return out, float("nan")


def tile(ax_a, ax_b, image_path, mask_path, title):
    with Image.open(image_path) as opened:
        img = opened.convert("RGB")
    img.thumbnail((320, 320))
    mask = Image.open(mask_path).convert("L").resize(img.size, Image.BILINEAR)
    m = np.asarray(mask)
    ax_a.imshow(img)
    if (m > 127).any() and not (m > 127).all():
        ax_a.contour(m > 127, levels=[0.5], colors="cyan", linewidths=1.0)
    ax_b.imshow(Image.composite(img, Image.new("RGB", img.size, (0, 200, 0)), mask))
    ax_a.set_title(title, fontsize=10, loc="left")
    for ax in (ax_a, ax_b):
        ax.axis("off")
    return float((m > 127).mean())


def make_sheets(args, folder):
    sample, kept = (train_sample if args.split == "train" else test_sample)(args, folder)
    rows, sheets = [], math.ceil(len(sample) / PER_SHEET)
    for s in range(sheets):
        part = sample[s * PER_SHEET:(s + 1) * PER_SHEET]
        fig, axes = plt.subplots(math.ceil(len(part) / 2), 4, figsize=(15, 3.4 * math.ceil(len(part) / 2)),
                                 squeeze=False)
        for k, (path, label, mask) in enumerate(part):
            i = s * PER_SHEET + k
            r, c = divmod(k, 2)
            letter = "abcdefghij"[k]
            area = tile(axes[r, 2 * c], axes[r, 2 * c + 1], os.path.join(args.image_root, path), mask,
                        f"{letter})  {label}")
            rows.append(dict(id=i, sheet=s + 1, letter=letter, path=path, label=label,
                             mask_area=round(area, 3), rating="", note=""))
        for k in range(len(part), axes.size // 2):
            for ax in axes[k // 2, 2 * (k % 2):2 * (k % 2) + 2]:
                ax.axis("off")
        fig.suptitle(f"Sheet {s + 1} of {sheets} ({args.split}): a-j, left to right then down", fontsize=14, y=0.99)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f"sheet_{s + 1:02d}.png"), dpi=90)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "ratings.csv"), index=False)
    print(f"Wrote {sheets} sheets and ratings.csv to {folder}")
    if not math.isnan(kept):
        pd.Series(dict(images_with_mask=kept)).to_csv(os.path.join(folder, "mask_coverage.csv"))


def rate(folder):
    path = os.path.join(folder, "ratings.csv")
    ratings = pd.read_csv(path, keep_default_na=False, dtype=str)
    for s, part in ratings.groupby(ratings["sheet"].astype(int)):
        if (part["rating"] != "").all():
            continue
        print(f"\nOpen {os.path.join(folder, f'sheet_{s:02d}.png')}")
        print("Letters: g good  m minor  c cut off  x extra  b both  ? unclear   (q = stop and save)")
        while True:
            text = input(f"{len(part)} letters for a-{part['letter'].iloc[-1]}: ").strip().lower().replace(" ", "")
            if text == "q":
                return
            if len(text) == len(part) and set(text) <= set(CODES):
                ratings.loc[part.index, "rating"] = list(text)
                ratings.to_csv(path, index=False)
                break
            print(f"Type exactly {len(part)} letters from g m c x b ?")
    print("All sheets rated. Now run: python rate_masks.py summary")


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def summary(folder):
    r = pd.read_csv(os.path.join(folder, "ratings.csv"), keep_default_na=False, dtype=str)
    r["mask_area"] = r["mask_area"].astype(float)
    done = r[r["rating"].isin(CODES)]
    if done.empty:
        raise SystemExit("No ratings yet. Run: python rate_masks.py rate")
    clear = done[done["rating"] != "?"]
    n = len(clear)
    print(f"{len(done)} rated ({len(done) - n} unclear), {len(r) - len(done)} not rated\n")
    rows = []
    for code, name in CODES.items():
        if code == "?":
            continue
        k = int((clear["rating"] == code).sum())
        rows.append(dict(rating=name, count=k, percent=100 * k / n if n else float("nan")))
    for name, codes in (("usable (good + minor)", "gm"), ("cut off (c + b)", "cb"), ("extra (x + b)", "xb")):
        k = int(clear["rating"].isin(list(codes)).sum())
        low, high = wilson(k, n)
        rows.append(dict(rating=name, count=k, percent=100 * k / n, ci_low=100 * low, ci_high=100 * high))
    table = pd.DataFrame(rows)
    print(table.round(1).to_string(index=False))
    print("\nMean mask area by rating:")
    print(clear.groupby("rating")["mask_area"].agg(["mean", "count"]).round(3).to_string())
    bad = clear[clear["rating"].isin(list("cxb"))]
    if len(bad):
        print("\nProblem masks:")
        print(bad[["id", "rating", "label", "path", "note"]].to_string(index=False))
    table.to_csv(os.path.join(folder, "summary.csv"), index=False)
    print(f"\nSaved {os.path.join(folder, 'summary.csv')}")


def main():
    args = get_args()
    folder = os.path.join(args.dest, args.split)
    os.makedirs(folder, exist_ok=True)
    if args.task == "sheet":
        if os.path.exists(os.path.join(folder, "ratings.csv")):
            raise SystemExit(f"{folder} already has sheets and ratings. Delete the folder to start over.")
        make_sheets(args, folder)
    elif args.task == "rate":
        rate(folder)
    else:
        summary(folder)


if __name__ == "__main__":
    main()
