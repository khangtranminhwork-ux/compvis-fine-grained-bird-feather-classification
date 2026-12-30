"""Interpretability for the trained models (objective O3). Inference only.

  python interpret.py --models resnet50 bcnn efficientnet_b0 swin_t

Run from the repository root. The FIRST model chooses the example images and
species, so every model is explained on the same ones.

Writes to <out>/explain/:
  cases_*.png                 Grad-CAM, one row per image, one column per model
  <model>/channels_<sp>.png   channels that add most to a species' score, each
                              with its top-activating test images
  <model>/top_channels.csv    the same ranking for every species
  summary.csv                 heatmap check (deletion test)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from data import (FeatherDataset, Letterbox, get_transforms, load_class_map,
                  normalize_relative_path, read_csv)
import models  # noqa: F401
from registry import build_model


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["resnet50", "bcnn", "efficientnet_b0", "swin_t"])
    p.add_argument("--out", default="outputs_top100")
    p.add_argument("--test-csv", default="data/test_top_100_species.csv")
    p.add_argument("--image-root", default="images")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--species", nargs="*", help="default: 5 lowest-recall species of the first model")
    p.add_argument("--n-cases", type=int, default=6)
    p.add_argument("--top-channels", type=int, default=5)
    p.add_argument("--top-images", type=int, default=8)
    p.add_argument("--n-check", type=int, default=200, help="images used for the heatmap checks")
    p.add_argument("--padding", action="store_true", help="use for models trained with --padding")
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    return p.parse_args()


def cam_layer(name, model):
    """The module whose output is the last spatial feature map (B,C,H,W)."""
    base = name.replace("_fusion", "")
    if base == "resnet50":
        return model.features[-2]          # layer4
    if base == "efficientnet_b0":
        return model.features[0]           # before average pooling
    if base == "swin_t":
        return model.features[2]           # after norm + permute
    if base == "bcnn":
        return model.features              # relu5_3
    raise KeyError(f"No Grad-CAM layer defined for '{name}'")


def load_model(name, num_classes, args, device):
    wdir = os.path.join(args.out, "weights", name)
    dim = 0
    cfg = os.path.join(wdir, "model_config.json")
    if os.path.exists(cfg):
        with open(cfg) as f:
            dim = json.load(f).get("handcrafted_dim", 0)
    kwargs = {"handcrafted_dim": dim} if dim else {}
    model = build_model(name, num_classes, pretrained=False, **kwargs)
    model.load_state_dict(torch.load(os.path.join(wdir, "best.pt"), map_location="cpu"))
    return model.to(device).eval(), dim


def handcrafted_matrix(df, cmap, args):
    """Handcrafted vectors in df order, reusing test.py's cache when it is complete."""
    d = os.path.join(args.out, "features", "handcrafted_test")
    fpath, mpath = os.path.join(d, "features.npy"), os.path.join(d, "metadata.csv")
    spath = os.path.join(d, "feature_schema.json")
    wanted = [normalize_relative_path(p) for p in df["path"]]

    def cached_rows():
        if not all(os.path.exists(x) for x in (fpath, mpath, spath)):
            return None
        with open(spath) as f:
            if json.load(f)["image_size"] != args.img_size:
                return None
        rows = {normalize_relative_path(p): i for i, p in enumerate(pd.read_csv(mpath)["path"])}
        return rows if all(w in rows for w in wanted) else None

    rows = cached_rows()
    if rows is None:
        from test import _make_test_feature_dataset
        _make_test_feature_dataset(df, cmap, args)
        rows = cached_rows()
    return torch.from_numpy(np.load(fpath)[[rows[w] for w in wanted]].astype(np.float32))


@torch.no_grad()
def scan(model, layer, loader, hand, labels, device):
    """One pass over the test set.
    contrib[i,c]: what channel c adds to the TRUE class logit of image i.
    For average-pooled models this is weight * activation (exact). For B-CNN it is
    that channel's row and column of the bilinear term (also sums to the logit)."""
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("map", o))
    h2 = model.fc.register_forward_pre_hook(lambda m, i: store.__setitem__("vec", i[0]))
    probs, probs_nohand, contrib, hi, lo = [], [], [], [], []
    start = 0
    for x, _ in loader:
        n = len(x)
        args_ = [x.to(device)]
        if hand is not None:
            args_.append(hand[start:start + n].to(device))
        logits = model(*args_).float()
        fmap, vec = store["map"].float(), store["vec"].float()
        C = fmap.shape[1]
        image_dim = model.fc.in_features - (hand.shape[1] if hand is not None else 0)
        for i in range(n):
            w = model.fc.weight[labels[start + i], :image_dim]
            term = w * vec[i, :image_dim]
            if image_dim == C * C:
                m = term.view(C, C)
                term = (m.sum(0) + m.sum(1)) / 2
            contrib.append(term.cpu())
        probs.append(logits.softmax(1).cpu())
        hi.append(fmap.amax((2, 3)).cpu())
        lo.append(fmap.amin((2, 3)).cpu())
        if hand is not None:            # same classifier, handcrafted part set to zero
            v = vec.clone()
            v[:, image_dim:] = 0
            probs_nohand.append(F.linear(v, model.fc.weight, model.fc.bias).softmax(1).cpu())
        start += n
    h1.remove()
    h2.remove()
    return dict(probs=torch.cat(probs), contrib=torch.stack(contrib),
                hi=torch.cat(hi), lo=torch.cat(lo),
                nohand=torch.cat(probs_nohand) if probs_nohand else None)


def grad_cam(model, layer, x, h, target):
    store = {}
    hook = layer.register_forward_hook(lambda m, i, o: store.__setitem__("map", o))
    x = x.clone().requires_grad_(True)
    logits = model(x, h) if h is not None else model(x)
    hook.remove()
    fmap = store["map"]
    grad, = torch.autograd.grad(logits[0, target], fmap)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam.float(), x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max().clamp_min(1e-30)
    return cam.detach().cpu().numpy(), logits.detach().float().softmax(1)[0].cpu()


def raw_image(args, path):
    img = Image.open(os.path.join(args.image_root, path)).convert("RGB")
    size = (args.img_size, args.img_size)
    return np.asarray(Letterbox(args.img_size)(img) if args.padding else img.resize(size))


def overlay(ax, img, heat=None, title=""):
    ax.imshow(img)
    if heat is not None:
        ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def heatmap_checks(model, layer, ds, hand, sample, args, device):
    """Deletion test: hide the hottest 20% of pixels, compare the confidence drop with
    hiding the same shape shifted elsewhere."""
    rng = np.random.default_rng(0)
    rows = []
    for i in sample:
        x = ds[i][0][None].to(device)
        h = hand[i:i + 1].to(device) if hand is not None else None
        with torch.no_grad():
            p0 = (model(x, h) if h is not None else model(x)).float().softmax(1)[0]
        k = int(p0.argmax())
        cam, _ = grad_cam(model, layer, x, h, k)
        if cam.max() <= 0:
            continue
        top = np.zeros(cam.size, dtype=bool)
        top[np.argsort(cam.ravel())[-cam.size // 5:]] = True
        top = top.reshape(cam.shape)
        shift = rng.integers(args.img_size // 4, 3 * args.img_size // 4, size=2)
        drops = []
        for mask in (top, np.roll(top, tuple(shift), axis=(0, 1))):
            masked = x.clone()
            masked[:, :, torch.from_numpy(mask.copy()).to(device)] = 0   # ImageNet mean
            with torch.no_grad():
                p = (model(masked, h) if h is not None else model(masked)).float().softmax(1)[0]
            drops.append(float(p0[k] - p[k]))
        rows.append((drops[0], drops[1]))
    return np.mean(rows, axis=0)


def channel_figure(model_scan, ds, layer, model, hand, species, k, idx, args, device, path):
    """Rows: channels adding most to species k. Columns: test images that fire them most."""
    labels = torch.tensor([ds.c2i[str(l)] for l in ds.df["label"]])
    mean = model_scan["contrib"][labels == k].mean(0)
    channels = mean.topk(args.top_channels).indices.tolist()
    fig, axes = plt.subplots(len(channels), args.top_images, squeeze=False,
                             figsize=(1.7 * args.top_images, 2.0 * len(channels)))
    for row, c in enumerate(channels):
        hi, lo = model_scan["hi"][:, c], model_scan["lo"][:, c]
        # Swin features are signed: follow the direction this species actually uses
        sign = 1.0
        if "swin" in os.path.basename(os.path.dirname(path)):
            w = float(model.fc.weight[k, c])
            sign = 1.0 if w >= 0 else -1.0
        peak = hi if sign > 0 else -lo
        best = peak.topk(min(args.top_images, len(peak))).indices.tolist()
        for col in range(args.top_images):
            ax = axes[row, col]
            if col >= len(best):
                ax.axis("off")
                continue
            i = best[col]
            store = {}
            hook = layer.register_forward_hook(lambda m, inp, o: store.__setitem__("map", o))
            x = ds[i][0][None].to(device)
            with torch.no_grad():
                model(x, hand[i:i + 1].to(device)) if hand is not None else model(x)
            hook.remove()
            act = F.relu(sign * store["map"][:, c:c + 1].float())
            act = F.interpolate(act, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            act = (act / peak[best[0]].clamp_min(1e-12).to(device)).clamp(0, 1).cpu().numpy()
            title = idx[int(labels[i])]
            if col == 0:
                title = f"channel {c} ({float(mean[c]):+.2f} logit)\n{title}"
            overlay(ax, raw_image(args, ds.df.iloc[i]["path"]), act, title)
    fig.suptitle(f"{species}: most important channels and their top-activating test images")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def case_figure(cases, col_names, panels, ds, idx, args, path, title):
    if not cases:
        return
    fig, axes = plt.subplots(len(cases), 1 + len(col_names), squeeze=False,
                             figsize=(2.3 * (1 + len(col_names)), 2.6 * len(cases)))
    for r, i in enumerate(cases):
        img = raw_image(args, ds.df.iloc[i]["path"])
        overlay(axes[r, 0], img, title=f"true: {ds.df.iloc[i]['label']}")
        for c, name in enumerate(col_names):
            cam, note = panels[name][i]
            overlay(axes[r, c + 1], img, cam, f"{name}\n{note}")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    args = get_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmap = load_class_map(os.path.join(args.out, "classes.json"))
    idx = {i: c for c, i in cmap.items()}
    df = read_csv(args.test_csv, args.image_root, args.file_col, args.label_col)
    ds = FeatherDataset(df, args.image_root, cmap, get_transforms(args.img_size, False, args.padding))
    loader = DataLoader(ds, args.batch_size, num_workers=args.workers)
    labels = torch.tensor([cmap[str(l)] for l in df["label"]])
    root = os.path.join(args.out, "explain")
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(42)
    sample = rng.choice(len(ds), min(args.n_check, len(ds)), replace=False).tolist()

    hand_all, cases, species, summary, done = None, None, None, [], []
    cam_pred, cam_true = {}, {}
    for name in args.models:
        if not os.path.exists(os.path.join(args.out, "weights", name, "best.pt")):
            print(f"[{name}] no best.pt, skipping")
            continue
        model, dim = load_model(name, len(cmap), args, device)
        layer = cam_layer(name, model)
        hand = None
        if dim:
            if hand_all is None:
                hand_all = handcrafted_matrix(df, cmap, args)
            hand = hand_all
        print(f"[{name}] scanning {len(ds)} test images")
        s = scan(model, layer, loader, hand, labels, device)
        conf, pred = s["probs"].max(1)
        correct = pred == labels
        print(f"[{name}] top-1 {correct.float().mean():.4f}  (should match results/summary.csv)")

        if cases is None:          # chosen once, by the first model
            right, seen = [], set()
            for i in rng.permutation(len(ds)).tolist():
                if correct[i] and int(labels[i]) not in seen and len(right) < args.n_cases:
                    right.append(i)
                    seen.add(int(labels[i]))
            wrong = sorted((~correct).nonzero().flatten().tolist(),
                           key=lambda i: -float(conf[i]))[:args.n_cases]
            cases = (right, wrong)
            recall = {k: float(correct[labels == k].float().mean()) for k in labels.unique().tolist()}
            species = args.species or [idx[k] for k in sorted(recall, key=recall.get)[:5]]
            unknown = [sp for sp in species if sp not in cmap]
            if unknown:
                raise SystemExit(f"Unknown species {unknown}; spell them as in classes.json")

        cam_pred[name], cam_true[name] = {}, {}
        for i in cases[0] + cases[1]:
            x = ds[i][0][None].to(device)
            h = hand[i:i + 1].to(device) if hand is not None else None
            cam, p = grad_cam(model, layer, x, h, int(pred[i]))
            cam_pred[name][i] = (cam, f"pred: {idx[int(pred[i])]} ({float(p[pred[i]]):.2f})")
            cam, p = grad_cam(model, layer, x, h, int(labels[i]))
            cam_true[name][i] = (cam, f"score for true class ({float(p[labels[i]]):.2f})")

        mdir = os.path.join(root, name)
        os.makedirs(mdir, exist_ok=True)
        table = []
        for k in labels.unique().tolist():
            mean = s["contrib"][labels == k].mean(0)
            total = float(mean.clamp_min(0).sum())
            top = mean.topk(args.top_channels)
            for rank, (v, c) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
                table.append(dict(species=idx[k], rank=rank, channel=c, mean_logit_contribution=v,
                                  share_of_positive=v / max(total, 1e-12)))
        pd.DataFrame(table).to_csv(os.path.join(mdir, "top_channels.csv"), index=False)
        for sp in species:
            fname = os.path.join(mdir, f"channels_{sp.replace(' ', '_')}.png")
            channel_figure(s, ds, layer, model, hand, sp, cmap[sp], idx, args, device, fname)

        print(f"[{name}] heatmap checks on {len(sample)} images")
        drop, drop_shift = heatmap_checks(
            model, layer, ds, hand, sample, args, device)
        row = dict(model=name, top1=float(correct.float().mean()),
                   drop_hide_hot=drop, drop_hide_shifted=drop_shift)
        if s["nohand"] is not None:
            row["top1_handcrafted_zeroed"] = float((s["nohand"].argmax(1) == labels).float().mean())
        summary.append(row)
        pd.DataFrame(summary).to_csv(os.path.join(root, "summary.csv"), index=False)
        done.append(name)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not done:
        raise SystemExit(f"No weights found under {args.out}/weights/")
    right, wrong = cases
    chooser = done[0]
    case_figure(right, done, cam_pred, ds, idx, args, os.path.join(root, "cases_correct.png"),
                f"Correct predictions of {chooser}")
    case_figure(wrong, done, cam_pred, ds, idx, args, os.path.join(root, "cases_wrong_predicted.png"),
                f"Most confident mistakes of {chooser}: evidence for each model's prediction")
    case_figure(wrong, done, cam_true, ds, idx, args, os.path.join(root, "cases_wrong_true.png"),
                f"Same images: evidence for the TRUE class")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Saved to {root}")


if __name__ == "__main__":
    main()
