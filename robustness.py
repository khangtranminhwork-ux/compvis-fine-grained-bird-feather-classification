"""How often do predictions change under controlled image changes? Inference only.

  python robustness.py --preview                  # look at the changes and masks first
  python robustness.py --limit 64                 # quick trial run
  python robustness.py                            # all 8 models, stretched
  python robustness.py --out outputs_top100_pad --padding

Writes to <out>/robustness/ (robustness_limitN/ with --limit):
  summary.csv            one row per model and condition
  predictions/<cond>.csv per-image predictions; finished conditions are reused
  preview.png            (--preview) every condition on a few test images
and saves feather masks to <out>/robustness_masks_u2net/.
Delete <out>/robustness/ after retraining, or old predictions will be reused.
Needs: pip install rembg onnxruntime
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

import corruptions
from data import Letterbox, get_transforms, load_class_map, read_csv
from feature_extractor import BirdFeatherFeatureExtractor
import models  # noqa: F401
from registry import build_model, resolve_names
from scipy.ndimage import gaussian_filter

def rotate(angle):
    """Rotate, filling the corners with a smooth estimate of the nearby background."""
    def f(img):
        if angle % 90 == 0:
            return img.rotate(angle, expand=True)
        out = img.rotate(angle, resample=Image.BICUBIC, expand=True)
        inside = Image.new("L", img.size, 255).rotate(angle, expand=True)
        inside = inside.filter(ImageFilter.MinFilter(5))  # drop the dark fringe at the edge

        # the fill is smooth, so work it out on a small copy (much faster)
        small = img.copy()
        small.thumbnail((128, 128))
        a = np.asarray(small)
        band = np.ones(a.shape[:2], bool)  # background samples: a thin edge band
        t = max(2, min(a.shape[:2]) // 25)
        band[t:-t, t:-t] = False
        median = np.median(a[band], axis=0)
        band &= np.abs(a - median).max(axis=2) < 30  # skip feathers touching the edge

        colour = np.asarray(small.rotate(angle, expand=True), np.float32)
        weight = np.asarray(Image.fromarray(band.astype(np.uint8) * 255)
                            .rotate(angle, expand=True), np.float32) / 255
        sigma = 0.08 * max(a.shape[:2])
        total = gaussian_filter(weight, sigma)[..., None]
        colour = gaussian_filter(colour * weight[..., None], (sigma, sigma, 0))
        fill = (colour + 1e-6 * median) / (total + 1e-6)
        fill = Image.fromarray(fill.clip(0, 255).astype(np.uint8)).resize(out.size, Image.BILINEAR)
        return Image.composite(out, fill, inside)
    return f


def enhance(kind, factor):
    return lambda img: kind(img).enhance(factor)


def hue(shift):
    """Shift hue by `shift` degrees."""
    def f(img):
        hsv = np.array(img.convert("HSV"))
        hsv[..., 0] = (hsv[..., 0].astype(int) + round(shift * 256 / 360)) % 256
        return Image.fromarray(hsv, "HSV").convert("RGB")
    return f


def tint(r, g, b):
    def f(img):
        a = np.asarray(img, dtype=np.float32) * (r, g, b)
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return f


MASK_MODEL = "u2net"  # keeps more of the feather than isnet-general-use on sample images
_SESSION = None
MASK_DIR = None  # set in main(); masks are computed once and saved here


def foreground(img):
    """Soft feather mask from a pretrained background remover (rembg).
    Returns None if it kept almost nothing or almost everything."""
    global _SESSION
    key = hashlib.md5(img.tobytes()).hexdigest()
    path = os.path.join(MASK_DIR, key + ".png")
    if os.path.exists(path):
        mask = Image.open(path).convert("L")
    else:
        from rembg import new_session, remove
        if _SESSION is None:
            _SESSION = new_session(MASK_MODEL)
        mask = remove(img, session=_SESSION, only_mask=True).convert("L")
        tmp = f"{path}.{os.getpid()}.tmp"
        mask.save(tmp, format="PNG")
        os.replace(tmp, path)
    if not 0.05 < (np.asarray(mask) > 127).mean() < 0.95:
        return None
    # firm up half-transparent areas so feathers are not faded into the new background
    return mask.point(lambda v: min(255, max(0, (v - 20) * 4)))


def wood(size):
    """Synthetic wood grain, identical on every run."""
    w, h = size
    rng = np.random.default_rng(0)
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    grain = np.sin(x / 7.0 + 2.0 * np.sin(y / 90.0)) * 0.12 + rng.normal(0, 0.04, (h, w))
    a = np.array((150, 100, 60), np.float32) * (1 + grain[..., None])
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def background(fill):
    def f(img):
        mask = foreground(img)
        if mask is None:
            return img
        bg = wood(img.size) if fill == "wood" else Image.new("RGB", img.size, fill)
        return Image.composite(img, bg, mask)
    return f


B, C, S = ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color
CONDITIONS = {  # name: (group, function)
    "clean": ("clean", lambda img: img),
    "brightness_0.6": ("lighting", enhance(B, 0.6)),
    "brightness_1.4": ("lighting", enhance(B, 1.4)),
    "contrast_0.6": ("lighting", enhance(C, 0.6)),
    "contrast_1.4": ("lighting", enhance(C, 1.4)),
    "saturation_0.5": ("colour", enhance(S, 0.5)),
    "saturation_1.5": ("colour", enhance(S, 1.5)),
    "greyscale": ("colour", enhance(S, 0.0)),
    "hue_-20": ("colour", hue(-20)),
    "hue_+20": ("colour", hue(20)),
    "warm": ("colour", tint(1.15, 1.0, 0.85)),
    "cool": ("colour", tint(0.85, 1.0, 1.15)),
    "rotate_-30": ("orientation", rotate(-30)),
    "rotate_-15": ("orientation", rotate(-15)),
    "rotate_+15": ("orientation", rotate(15)),
    "rotate_+30": ("orientation", rotate(30)),
    "rotate_90": ("orientation", rotate(90)),
    "rotate_180": ("orientation", rotate(180)),
    "rotate_270": ("orientation", rotate(270)),
    "flip_horizontal": ("orientation", ImageOps.mirror),
    "background_white": ("background", background((255, 255, 255))),
    "background_grey": ("background", background((128, 128, 128))),
    "background_black": ("background", background((0, 0, 0))),
    "background_wood": ("background", background("wood")),
}


def noisy(fn, level):
    def f(img):
        # seeded by the image content, so every run and every model sees the same noise
        seed = int(hashlib.md5(img.tobytes()).hexdigest()[:8], 16)
        return fn(img, level, np.random.default_rng(seed))
    return f


EXTRA_CONDITIONS = {  # only run with --extra or when named in --conditions
    "gaussian_0.04": ("noise", noisy(corruptions.gaussian_noise, 0.04)),
    "gaussian_0.08": ("noise", noisy(corruptions.gaussian_noise, 0.08)),
    "saltpepper_0.01": ("noise", noisy(corruptions.salt_pepper, 0.01)),
    "saltpepper_0.03": ("noise", noisy(corruptions.salt_pepper, 0.03)),
    "blur_1": ("quality", noisy(corruptions.blur, 1.0)),
    "jpeg_30": ("quality", noisy(corruptions.jpeg, 30)),
    "downscale_0.5": ("quality", noisy(corruptions.downscale, 0.5)),
}
BASE_NAMES = list(CONDITIONS)
CONDITIONS.update(EXTRA_CONDITIONS)


def at_input_size(img, size, padding):
    return Letterbox(size)(img) if padding else img.resize((size, size), Image.BILINEAR)


class ChangedDataset(Dataset):
    """Applies one condition to the original image, then the usual preprocessing."""

    def __init__(self, df, root, condition, img_size, padding, handcrafted):
        self.paths = [os.path.join(root, p) for p in df["path"]]
        self.condition, self.handcrafted, self.img_size = condition, handcrafted, img_size
        self.tf = get_transforms(img_size, False, padding)
        self.tf_padding = padding
        self._extractor = None
        self.mask_dir = MASK_DIR

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        global MASK_DIR
        MASK_DIR = self.mask_dir
        change = CONDITIONS[self.condition][1]
        with Image.open(self.paths[i]) as opened:
            raw = opened.convert("RGB")
            upright = ImageOps.exif_transpose(opened).convert("RGB")
        if self.condition in EXTRA_CONDITIONS:  # corrupt at input size, not at photo size
            raw = at_input_size(raw, self.img_size, self.tf_padding)
            upright = at_input_size(upright, self.img_size, self.tf_padding)
        changed = change(raw)
        hand = torch.zeros(0)
        if self.handcrafted:  # recomputed from the CHANGED image, as test.py would
            if self._extractor is None:
                self._extractor = BirdFeatherFeatureExtractor(image_size=self.img_size, use_bcnn=False)
            same = upright.size == raw.size and upright.tobytes() == raw.tobytes()
            rgb = self._extractor.prepare(changed if same else change(upright))
            vector, _ = self._extractor.combine(self._extractor.extract_handcrafted(rgb))
            hand = torch.from_numpy(vector.astype(np.float32))
        return self.tf(changed), hand


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--out", default="outputs_top100")
    p.add_argument("--test-csv", default="data/test_top_100_species.csv")
    p.add_argument("--image-root", default="images")
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--padding", action="store_true", help="use for models trained with --padding")
    p.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), help="default: all")
    p.add_argument("--extra", action="store_true",
                   help="also run noise/quality conditions; writes summary_extra.csv")
    p.add_argument("--limit", type=int, help="random subset of this many images, for a trial")
    p.add_argument("--preview", action="store_true", help="only save preview.png")
    return p.parse_args()


def preview(df, args, names, path, n=8, cell=160):
    sample = df.sample(min(n, len(df)), random_state=0)["path"].tolist()
    sheet = Image.new("RGB", (150 + cell * len(sample), cell * len(names)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, name in enumerate(names):
        draw.text((5, row * cell + cell // 2), name, fill="black")
        for col, p in enumerate(sample):
            with Image.open(os.path.join(args.image_root, p)) as opened:
                img = opened.convert("RGB")
                if name in EXTRA_CONDITIONS:
                    img = at_input_size(img, args.img_size, args.padding)
                img = CONDITIONS[name][1](img)
            img.thumbnail((cell - 6, cell - 6))
            sheet.paste(img, (150 + col * cell, row * cell))
    sheet.save(path)
    print(f"Saved {path}")


def load_models(args, num_classes, device):
    loaded = {}
    for name in resolve_names(args.models):
        wdir = os.path.join(args.out, "weights", name)
        wpath = os.path.join(wdir, "best.pt")
        if not os.path.exists(wpath):
            print(f"[{name}] no weights at {wpath}, skipping")
            continue
        dim = 0
        cfg = os.path.join(wdir, "model_config.json")
        if os.path.exists(cfg):
            with open(cfg) as f:
                dim = json.load(f).get("handcrafted_dim", 0)
        kwargs = {"handcrafted_dim": dim} if dim else {}
        model = build_model(name, num_classes, pretrained=False, **kwargs)
        model.load_state_dict(torch.load(wpath, map_location="cpu"))
        loaded[name] = (model.to(device).eval(), dim)
    if not loaded:
        raise SystemExit(f"No weights found under {args.out}/weights/")
    return loaded


@torch.no_grad()
def run_condition(condition, loaded, df, args, idx, device):
    """One pass over the images; every model sees the same batch."""
    need_hand = any(dim for _, dim in loaded.values())
    ds = ChangedDataset(df, args.image_root, condition, args.img_size, args.padding, need_hand)
    loader = DataLoader(ds, args.batch_size, num_workers=args.workers)
    probs = {name: [] for name in loaded}
    for x, hand in loader:
        x, hand = x.to(device), hand.to(device)
        for name, (model, dim) in loaded.items():
            logits = model(x, hand) if dim else model(x)
            probs[name].append(logits.float().softmax(1).cpu())
    frames = []
    for name, chunks in probs.items():
        conf, pred = torch.cat(chunks).max(1)
        frames.append(pd.DataFrame(dict(model=name, path=df["path"], label=df["label"],
                                        pred=[idx[i] for i in pred.tolist()],
                                        confidence=conf.numpy())))
    return pd.concat(frames, ignore_index=True)


def main():
    global MASK_DIR
    args = get_args()
    df = read_csv(args.test_csv, args.image_root, args.file_col, args.label_col)
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=42).reset_index(drop=True)
    names = args.conditions or (list(CONDITIONS) if args.extra else BASE_NAMES)
    # keep the original summary.csv and preview.png untouched when extras are involved
    suffix = "_extra" if set(names) & set(EXTRA_CONDITIONS) else ""
    names = ["clean"] + [n for n in names if n != "clean"]
    root = os.path.join(args.out, "robustness" + (f"_limit{args.limit}" if args.limit else ""))
    pred_dir = os.path.join(root, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    MASK_DIR = os.path.join(args.out, f"robustness_masks_{MASK_MODEL}")
    os.makedirs(MASK_DIR, exist_ok=True)

    if args.preview:
        preview(df, args, names, os.path.join(root, f"preview{suffix}.png"))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, {len(df)} images, {len(names)} conditions")
    cmap = load_class_map(os.path.join(args.out, "classes.json"))
    idx = {i: c for c, i in cmap.items()}
    loaded = load_models(args, len(cmap), device)

    # How often could the background actually be replaced?
    mask_ok = None
    if any(CONDITIONS[n][0] == "background" for n in names):
        print("Checking segmentation masks")
        ok = []
        for p in df["path"]:
            with Image.open(os.path.join(args.image_root, p)) as opened:
                ok.append(foreground(opened.convert("RGB")) is not None)
        mask_ok = np.array(ok)
        print(f"Mask usable for {mask_ok.sum()}/{len(df)} images")

    summary, clean = [], None
    for condition in names:
        path = os.path.join(pred_dir, f"{condition}.csv")
        result = pd.read_csv(path) if os.path.exists(path) else None
        if result is None or any((result["model"] == m).sum() != len(df) for m in loaded):
            start = time.time()
            result = run_condition(condition, loaded, df, args, idx, device)
            result.to_csv(path, index=False)
            print(f"{condition}: done in {time.time() - start:.0f}s")
        group = CONDITIONS[condition][0]
        preds = {m: result[result["model"] == m].reset_index(drop=True) for m in loaded}
        if condition == "clean":
            clean = preds
        # background rows are scored only on images whose background was really replaced
        keep = mask_ok if group == "background" else np.ones(len(df), bool)
        for m, r in preds.items():
            r, c = r[keep], clean[m][keep]
            right, was_right = r["pred"] == r["label"], c["pred"] == c["label"]
            summary.append(dict(
                model=m, group=group, condition=condition, n=int(keep.sum()),
                top1=right.mean(), clean_top1=was_right.mean(),
                drop_points=100 * (was_right.mean() - right.mean()),
                changed_pct=100 * (r["pred"] != c["pred"]).mean(),
                right_to_wrong=int((was_right & ~right).sum()),
                wrong_to_right=int((~was_right & right).sum()),
                clean_confidence=c["confidence"].mean(), confidence=r["confidence"].mean()))
        pd.DataFrame(summary).to_csv(os.path.join(root, f"summary{suffix}.csv"), index=False)

    table = pd.DataFrame(summary)
    print("\nPredictions changed (%), mean per group:")
    print(table[table["group"] != "clean"].pivot_table(
        index="model", columns="group", values="changed_pct").round(2).to_string())
    print("\nClean top-1:")
    print(table[table["condition"] == "clean"][["model", "top1"]].to_string(index=False))
    print(f"\nSaved {os.path.join(root, f'summary{suffix}.csv')}")


if __name__ == "__main__":
    main()

