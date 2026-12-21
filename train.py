"""Train one or many models. Writes weights + history to <out>/weights/<model>/.
Example: python train.py --models bcnn --epochs 30
         python train.py --models bcnn resnet50 --epochs 30
         python train.py --models all"""
import argparse
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from data import (FeatherDataset, build_class_map, get_transforms, read_csv,
                  save_class_map)
import models  # noqa: F401  (registers all models)
from registry import build_model, resolve_names


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="names or 'all'")
    p.add_argument("--train-csv", default="data/train_all_species.csv")
    p.add_argument("--image-root", default="images")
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
    return p.parse_args()


def run_epoch(model, loader, loss_fn, device, opt=None, scaler=None, clip=0.0):
    train = opt is not None
    model.train(train)
    tot_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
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


def train_model(name, args, tr_ds, va_ds, num_classes, device):
    out_dir = os.path.join(args.out, "weights", name)
    os.makedirs(out_dir, exist_ok=True)
    tl = DataLoader(tr_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True)
    vl = DataLoader(va_ds, args.batch_size, num_workers=args.workers, pin_memory=True)

    model = build_model(name, num_classes).to(device)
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


def main():
    args = get_args()
    names = resolve_names(args.models)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = read_csv(args.train_csv, args.image_root, args.file_col, args.label_col)
    cmap = build_class_map(df)
    os.makedirs(args.out, exist_ok=True)
    save_class_map(cmap, os.path.join(args.out, "classes.json"))
    tr_df, va_df = train_test_split(df, test_size=args.val_frac, random_state=args.seed,
                                    stratify=df["label"] if df["label"].value_counts().min() > 1 else None)
    tr_ds = FeatherDataset(tr_df, args.image_root, cmap, get_transforms(args.img_size, True))
    va_ds = FeatherDataset(va_df, args.image_root, cmap, get_transforms(args.img_size, False))
    print(f"{len(cmap)} classes | train {len(tr_ds)} | val {len(va_ds)} | models {names}")

    for name in names:
        try:
            train_model(name, args, tr_ds, va_ds, len(cmap), device)
        except Exception as e:           # one failing model shouldn't kill the rest
            print(f"[{name}] FAILED: {e!r}")


if __name__ == "__main__":
    main()


# python train.py --models bcnn --train-csv data/train_top_50_species.csv --image-root images --out outputs_top50 --img-size 224 --batch-size 16 --epochs 20 --warmup-epochs 5