"""Evaluate one or many trained models. Reads weights from <out>/weights/<model>/,
writes <out>/results/<model>_predictions.csv and <out>/results/summary.csv.
Example: python test.py --models bcnn --test-csv data/test_all_species.csv"""
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import FeatherDataset, get_transforms, load_class_map, read_csv
import models  # noqa: F401  (registers all models)
from registry import build_model, resolve_names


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
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
    return torch.cat(probs)


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmap = load_class_map(os.path.join(args.out, "classes.json"))
    idx2c = {i: c for c, i in cmap.items()}
    df = read_csv(args.test_csv, args.image_root, args.file_col, args.label_col)
    ds = FeatherDataset(df, args.image_root, cmap, get_transforms(args.img_size, False))
    loader = DataLoader(ds, args.batch_size, num_workers=args.workers)
    res_dir = os.path.join(args.out, "results")
    os.makedirs(res_dir, exist_ok=True)
    true = torch.tensor([cmap[str(l)] for l in df["label"]])

    summary = []
    for name in resolve_names(args.models):
        wpath = os.path.join(args.out, "weights", name, f"{args.weights}.pt")
        if not os.path.exists(wpath):
            print(f"[{name}] no weights at {wpath}, skipping")
            continue
        model = build_model(name, len(cmap), pretrained=False).to(device)
        model.load_state_dict(torch.load(wpath, map_location=device))
        probs = predict(model, loader, device)
        top5 = probs.topk(min(5, probs.shape[1])).indices
        pred = top5[:, 0]
        out = df.copy()
        out["pred"] = [idx2c[i.item()] for i in pred]
        out["confidence"] = probs.max(1).values.numpy()
        out["correct"] = (pred == true).numpy()
        out.to_csv(os.path.join(res_dir, f"{name}_predictions.csv"), index=False)
        top1 = (pred == true).float().mean().item()
        top5a = (top5 == true[:, None]).any(1).float().mean().item()
        summary.append(dict(model=name, top1=top1, top5=top5a, n=len(df)))
        print(f"[{name}] top1 {top1:.4f} top5 {top5a:.4f}")

    if summary:
        sum_path = os.path.join(res_dir, "summary.csv")
        new_df = pd.DataFrame(summary)
        if os.path.exists(sum_path):
            new_df = pd.concat([pd.read_csv(sum_path), new_df]).drop_duplicates("model", keep="last")
        new_df.to_csv(sum_path, index=False)


if __name__ == "__main__":
    main()

# python test.py --models bcnn --test-csv data/test_top_50_species.csv --image-root images --out outputs_top50 --img-size 224 --batch-size 16