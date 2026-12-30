"""Evaluate one or many trained models. Reads weights from <out>/weights/<model>/,
writes <out>/results/<model>_predictions.csv and <out>/results/summary.csv.
Example: python test.py --models bcnn --test-csv data/test_all_species.csv"""
import argparse
import os
import json
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from extract_features import extract_dataset

from data import (FeatherDataset, FeatureAugmentedFeatherDataset, get_transforms,
                  load_class_map, normalize_relative_path, read_csv)
import models  # noqa: F401  (registers all models)
from registry import build_model, resolve_names

def _make_test_feature_dataset(df, cmap, args):
    feat_dir = os.path.abspath(os.path.join(args.out, "features", "handcrafted_test"))
    ext_args = SimpleNamespace(
        image_root=args.image_root, out=feat_dir, csv=None, file_col=args.file_col,
        label_col=args.label_col, img_size=args.img_size, batch_size=args.batch_size,
        no_bcnn=True, bcnn_weights=None, device="cpu",
    )
    extract_dataset(ext_args, image_paths=[Path(args.image_root) / p for p in df["path"].drop_duplicates()])
    meta = pd.read_csv(os.path.join(feat_dir, "metadata.csv"))
    feat_rows = {normalize_relative_path(p): r for r, p in enumerate(meta["path"])}
    return FeatureAugmentedFeatherDataset(df, args.image_root, cmap, get_transforms(args.img_size, False, args.padding),
                                         os.path.join(feat_dir, "features.npy"), feat_rows)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--test-csv", default="data/test_all_species.csv")
    p.add_argument("--image-root", default="images")
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    p.add_argument("--out", default="outputs")
    p.add_argument("--weights", default="best", choices=["best", "last"])
    p.add_argument("--img-size", type=int, default=448)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--padding", action="store_true",
                   help="keep aspect ratio and pad with white instead of stretching")
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        if len(batch) == 2:
            x, _ = batch
            handcrafted = None
        else:
            x, handcrafted, _ = batch
            handcrafted = handcrafted.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        out = model(x, handcrafted) if handcrafted is not None else model(x)
        probs.append(torch.softmax(out.float(), 1).cpu())
    return torch.cat(probs)


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmap = load_class_map(os.path.join(args.out, "classes.json"))
    idx2c = {i: c for c, i in cmap.items()}
    df = read_csv(args.test_csv, args.image_root, args.file_col, args.label_col)
    ds = FeatherDataset(df, args.image_root, cmap, get_transforms(args.img_size, False, args.padding))
    loader = DataLoader(ds, args.batch_size, num_workers=args.workers)
    res_dir = os.path.join(args.out, "results")
    os.makedirs(res_dir, exist_ok=True)
    true = torch.tensor([cmap[str(l)] for l in df["label"]])

    summary = []

    augmented_loader = None

    for name in resolve_names(args.models):
        wpath = os.path.join(args.out, "weights", name, f"{args.weights}.pt")
        if not os.path.exists(wpath):
            print(f"[{name}] no weights at {wpath}, skipping")
            continue

        cfg_path = os.path.join(args.out, "weights", name, "model_config.json")
        handcrafted_dim = 0
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                handcrafted_dim = json.load(f).get("handcrafted_dim", 0)

        kwargs = {"handcrafted_dim": handcrafted_dim} if handcrafted_dim > 0 else {}

        model = build_model(name, len(cmap), pretrained=False, **kwargs).to(device)
        model.load_state_dict(torch.load(wpath, map_location=device))

        if handcrafted_dim > 0:
            if augmented_loader is None:
                augmented_loader = DataLoader(_make_test_feature_dataset(df, cmap, args),
                                              args.batch_size, num_workers=args.workers)
            current_loader = augmented_loader
        else:
            current_loader = loader

        if device.type == "cuda":
            torch.cuda.synchronize()
        eval_start = time.time()

        probs = predict(model, current_loader, device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_eval_time = time.time() - eval_start

        top5 = probs.topk(min(5, probs.shape[1])).indices
        pred = top5[:, 0]
        out = df.copy()
        out["pred"] = [idx2c[i.item()] for i in pred]
        out["confidence"] = probs.max(1).values.numpy()
        out["correct"] = (pred == true).numpy()
        out.to_csv(os.path.join(res_dir, f"{name}_predictions.csv"), index=False)
        top1 = (pred == true).float().mean().item()
        top5a = (top5 == true[:, None]).any(1).float().mean().item()
        summary.append(dict(
            model=name,
            top1=top1,
            top5=top5a,
            n=len(df),
            time_sec=round(total_eval_time, 2),
            ms_per_image=round((total_eval_time / len(df)) * 1000, 2)
        ))
        print(f"[{name}] top1 {top1:.4f} top5 {top5a:.4f} | time {total_eval_time:.2f}s ({(total_eval_time/len(df))*1000:.1f}ms/img)")

        timer_dir = os.path.join(args.out, "timer", name)
        os.makedirs(timer_dir, exist_ok=True)
        with open(os.path.join(timer_dir, "test_time.json"), "w") as f:
            json.dump({
                "model": name,
                "output_dir": args.out,
                "total_seconds": round(total_eval_time, 3),
                "num_images": len(df),
                "ms_per_image": round((total_eval_time / len(df)) * 1000, 2),
                "fps": round(len(df) / max(total_eval_time, 1e-6), 2)
            }, f, indent=2)

    if summary:
        sum_path = os.path.join(res_dir, "summary.csv")
        new_df = pd.DataFrame(summary)
        if os.path.exists(sum_path):
            new_df = pd.concat([pd.read_csv(sum_path), new_df]).drop_duplicates("model", keep="last")
        new_df.to_csv(sum_path, index=False)


if __name__ == "__main__":
    main()

# python test.py --models bcnn --test-csv data/test_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16
# python test.py --models bcnn_fusion --test-csv data/test_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16
# python test.py --models resnet50 --test-csv data/test_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16
# python test.py --models resnet50_fusion --test-csv data/test_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16
# python test.py --models efficientnet_b0 efficientnet_b0_fusion --test-csv data/test_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16
# python test.py --models swin_t swin_t_fusion --test-csv data/test_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16