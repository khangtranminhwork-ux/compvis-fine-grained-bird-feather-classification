"""Train one or many models. Writes weights + history to <out>/weights/<model>/.
Example: python train.py --models bcnn --epochs 30
         python train.py --models bcnn resnet50 --epochs 30
         python train.py --models all"""
import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from extract_features import extract_dataset
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from data import (FeatherDataset, FeatureAugmentedFeatherDataset, build_class_map,
                  get_transforms, normalize_relative_path, read_csv, save_class_map)
from augment import CHOICES, AugmentedFeatherDataset
import models  # noqa: F401  (registers all models)
from registry import build_model, resolve_names


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="names or 'all'")
    p.add_argument("--train-csv", default="data/train_all_species.csv")
    p.add_argument("--image-root", default="images")
    p.add_argument("--feature-dir", default=None,
                   help="handcrafted feature output directory (default: <out>/features/handcrafted)")
    p.add_argument("--no-handcrafted", action="store_true",
                   help="train BCNN from images only")
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    p.add_argument("--out", default="outputs")
    p.add_argument("--img-size", type=int, default=448)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="epochs with frozen backbone (only for models that support it)")
    p.add_argument("--lr", type=float, default=None, help="head / warmup lr (default: model's own, else 1e-3)")
    p.add_argument("--finetune-lr", type=float, default=None, help="default: model's own, else 1e-4")
    p.add_argument("--weight-decay", type=float, default=None, help="default: model's own, else 5e-4")
    p.add_argument("--clip-grad", type=float, default=5.0, help="max grad norm (0 = off)")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-extract", action="store_true",
                   help="re-extract handcrafted features even if cached files exist")
    p.add_argument("--padding", action="store_true",
                   help="keep aspect ratio and pad with white instead of stretching")
    # optional augmentation: with none of these, training is unchanged
    p.add_argument("--augment", nargs="+", choices=CHOICES, default=[])
    p.add_argument("--rotate-deg", type=float, default=30, help="max rotation either way")
    p.add_argument("--jitter", type=float, default=0.25, help="brightness/contrast/saturation range")
    p.add_argument("--hue", type=float, default=0.03, help="hue range, fraction of the colour wheel")
    p.add_argument("--noise-prob", type=float, default=0.3, help="share of images given a noise type")
    p.add_argument("--bg-dir", default=None, help="folder of backgrounds to paste feathers on")
    p.add_argument("--mask-dir", default="generated/masks")
    p.add_argument("--bg-prob", type=float, default=0.5)
    return p.parse_args()


def _make_feature_augmented_datasets(df, train_df, val_df, class_to_idx, args):
    feature_dir = os.path.abspath(
        args.feature_dir or os.path.join(args.out, "features", "handcrafted")
    )
    extraction_args = SimpleNamespace(
        image_root=args.image_root,
        out=feature_dir,
        csv=None,
        file_col=args.file_col,
        label_col=args.label_col,
        img_size=args.img_size,
        batch_size=args.batch_size,
        no_bcnn=True,
        bcnn_weights=None,
        device="cpu",
    )
    image_paths = [
        Path(args.image_root) / path
        for path in df["path"].drop_duplicates()
    ]


    metadata_path = os.path.join(feature_dir, "metadata.csv")
    feature_path = os.path.join(feature_dir, "features.npy")

    cache_exists = os.path.exists(feature_path) and os.path.exists(metadata_path)

    # Re-extract if cache is missing OR if --force-extract was passed
    if not cache_exists or args.force_extract:
        if args.force_extract and cache_exists:
            print(f"--force-extract set: Re-extracting features to {feature_dir}...")
        extract_dataset(extraction_args, image_paths=image_paths)
    else:
        print(f"Reusing existing handcrafted features from {feature_dir}")

    metadata = pd.read_csv(metadata_path)
    feature_matrix = np.load(feature_path, mmap_mode="r")
    if len(metadata) != feature_matrix.shape[0]:
        raise RuntimeError("Feature metadata and matrix have different row counts")

    feature_rows = {
        normalize_relative_path(path): row
        for row, path in enumerate(metadata["path"])
    }
    requested_paths = {
        normalize_relative_path(path) for path in df["path"]
    }
    missing = requested_paths - set(feature_rows)
    if missing:
        raise RuntimeError(
            f"Missing handcrafted features for {len(missing)} training images"
        )
    handcrafted_dim = int(feature_matrix.shape[1])
    del feature_matrix

    train_dataset = FeatureAugmentedFeatherDataset(
        train_df, args.image_root, class_to_idx, get_transforms(args.img_size, True, args.padding),
        feature_path, feature_rows,
    )
    val_dataset = FeatureAugmentedFeatherDataset(
        val_df, args.image_root, class_to_idx, get_transforms(args.img_size, False, args.padding),
        feature_path, feature_rows,
    )
    return train_dataset, val_dataset, handcrafted_dim, feature_dir


def run_epoch(model, loader, loss_fn, device, opt=None, scaler=None, clip=0.0):
    train = opt is not None
    model.train(train)
    tot_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            if len(batch) == 2:
                x, y = batch
                handcrafted = None
            elif len(batch) == 3:
                x, handcrafted, y = batch
            else:
                raise ValueError(f"Expected 2 or 3 batch items, got {len(batch)}")
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if handcrafted is not None:
                handcrafted = handcrafted.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = (
                    model(x, handcrafted)
                    if handcrafted is not None
                    else model(x)
                )
                loss = loss_fn(out, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if clip > 0:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def make_opt(model, lr, wd):
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                           lr=lr, momentum=0.9, weight_decay=wd)


def train_model(name, args, tr_ds, va_ds, num_classes, device,
                handcrafted_dim=0, feature_dir=None):

    model_start_time = time.time()

    out_dir = os.path.join(args.out, "weights", name)
    os.makedirs(out_dir, exist_ok=True)
    # own generator: every model gets the same batch order and augmentations
    tl = DataLoader(tr_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True,
                    generator=torch.Generator().manual_seed(args.seed))
    vl = DataLoader(va_ds, args.batch_size, num_workers=args.workers, pin_memory=True)

    model_kwargs = {"handcrafted_dim": handcrafted_dim} if handcrafted_dim > 0 else {}
    model = build_model(name, num_classes, **model_kwargs).to(device)
    if handcrafted_dim:
        with open(os.path.join(out_dir, "model_config.json"), "w") as config_file:
            json.dump({
                "handcrafted_dim": handcrafted_dim,
                "feature_dir": feature_dir,
            }, config_file, indent=2)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    has_freeze = hasattr(model, "set_backbone_trainable") and args.warmup_epochs > 0

    # hyper-parameters: command line > model's own `hparams` > global default
    hp = getattr(model, "hparams", {})
    lr = args.lr if args.lr is not None else hp.get("lr", 1e-3)
    ft_lr = args.finetune_lr if args.finetune_lr is not None else hp.get("finetune_lr", 1e-4)
    wd = args.weight_decay if args.weight_decay is not None else hp.get("weight_decay", 5e-4)
    print(f"[{name}] lr {lr} | finetune lr {ft_lr} | wd {wd} | clip {args.clip_grad}")

    if has_freeze:
        model.set_backbone_trainable(False)
        opt = make_opt(model, lr, wd)
    else:
        opt = make_opt(model, ft_lr, wd)
    sched = None
    hist, best = [], 0.0

    for ep in range(1, args.epochs + 1):
        if has_freeze and ep == args.warmup_epochs + 1:   # switch to full fine-tune
            model.set_backbone_trainable(True)
            opt = make_opt(model, ft_lr, wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.epochs - args.warmup_epochs)
        t0 = time.time()
        trl, tra = run_epoch(model, tl, loss_fn, device, opt, scaler, args.clip_grad)
        val, vaa = run_epoch(model, vl, loss_fn, device)
        if sched:
            sched.step()
        hist.append(dict(epoch=ep, train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa))
        pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
        torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
        if vaa > best:
            best = vaa
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        print(f"[{name}] ep {ep}/{args.epochs} train {tra:.3f} val {vaa:.3f} ({time.time()-t0:.0f}s)")
    print(f"[{name}] best val acc {best:.4f}")

    total_elapsed = time.time() - model_start_time

    timer_dir = os.path.join(args.out, "timer", name)

    os.makedirs(timer_dir, exist_ok=True)
    with open(os.path.join(timer_dir, "training_time.json"), "w") as f:
        json.dump({
            "model": name,
            "output_dir": args.out,
            "total_seconds": round(total_elapsed, 2),
            "formatted_time": f"{int(total_elapsed // 3600)}h {int((total_elapsed % 3600) // 60)}m {int(total_elapsed % 60)}s",
            "epochs": args.epochs,
            "seconds_per_epoch": round(total_elapsed / max(1, args.epochs), 2)
        }, f, indent=2)
    print(f"[{name}] Training time saved to {timer_dir}")


def main():
    args = get_args()
    names = resolve_names(args.models)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    augmented = bool(args.augment or args.bg_dir)
    if augmented:
        for name in names:
            wdir = os.path.join(args.out, "weights", name)
            if (os.path.exists(os.path.join(wdir, "best.pt"))
                    and not os.path.exists(os.path.join(wdir, "aug_config.json"))):
                raise SystemExit(f"{wdir} holds a run without augmentation. Use another --out.")

    df = read_csv(args.train_csv, args.image_root, args.file_col, args.label_col)
    cmap = build_class_map(df)
    os.makedirs(args.out, exist_ok=True)
    save_class_map(cmap, os.path.join(args.out, "classes.json"))
    tr_df, va_df = train_test_split(df, test_size=args.val_frac, random_state=args.seed,
                                    stratify=df["label"] if df["label"].value_counts().min() > 1 else None)
    tr_ds = FeatherDataset(tr_df, args.image_root, cmap, get_transforms(args.img_size, True, args.padding))
    va_ds = FeatherDataset(va_df, args.image_root, cmap, get_transforms(args.img_size, False, args.padding))
    print(f"{len(cmap)} classes | train {len(tr_ds)} | val {len(va_ds)} | models {names}")

    model_needs_handcrafted = {}
    for name in names:
        probe = build_model(name, len(cmap), pretrained=False)
        model_needs_handcrafted[name] = getattr(probe, "uses_handcrafted", False) and not args.no_handcrafted
        del probe

    if augmented:
        # handcrafted vectors are cached from clean images, so they would not match
        if any(model_needs_handcrafted.values()):
            raise SystemExit("--augment/--bg-dir do not support fusion models")
        tr_ds = AugmentedFeatherDataset(tr_df, args.image_root, cmap, args)  # validation stays clean
        keys = ["augment", "rotate_deg", "jitter", "hue", "noise_prob", "bg_dir", "bg_prob"]
        for name in names:
            wdir = os.path.join(args.out, "weights", name)
            os.makedirs(wdir, exist_ok=True)
            with open(os.path.join(wdir, "aug_config.json"), "w") as config_file:
                json.dump({k: getattr(args, k) for k in keys}, config_file, indent=2)

    fused_tr_ds = fused_va_ds = None
    handcrafted_dim = 0
    feature_dir = None

    # Only extract if at least one model in this run actually needs handcrafted features
    if any(model_needs_handcrafted.values()):
        fused_tr_ds, fused_va_ds, handcrafted_dim, feature_dir = (
            _make_feature_augmented_datasets(df, tr_df, va_df, cmap, args)
        )
        print(f"Handcrafted descriptor extracted: {handcrafted_dim} dimensions")

    for name in names:
        try:
            if model_needs_handcrafted.get(name, False) and fused_tr_ds is not None:
                model_tr_ds, model_va_ds = fused_tr_ds, fused_va_ds
                model_feature_dim = handcrafted_dim
                model_feature_dir = feature_dir
            else:
                model_tr_ds, model_va_ds = tr_ds, va_ds
                model_feature_dim = 0
                model_feature_dir = None
            train_model(
                name, args, model_tr_ds, model_va_ds, len(cmap), device,
                handcrafted_dim=model_feature_dim,
                feature_dir=model_feature_dir,
            )
        except Exception as e:           # one failing model shouldn't kill the rest
            print(f"[{name}] FAILED: {e!r}")


if __name__ == "__main__":
    main()



# python train.py --models bcnn --train-csv data/train_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5
# python train.py --models bcnn_fusion --train-csv data/train_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5
# python train.py --models resnet50 --train-csv data/train_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5
# python train.py --models resnet50_fusion --train-csv data/train_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5
# python train.py --models efficientnet_b0 efficientnet_b0_fusion --train-csv data/train_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5
# python train.py --models swin_t swin_t_fusion --train-csv data/train_top_100_species.csv --image-root images --out outputs_top100 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5


