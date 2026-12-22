"""Make figures from the intermediate files written by train.py and test.py.
Needs no torch / GPU: it only reads CSVs (and images for the error gallery).

  <out>/weights/<model>/history.csv        -> training curves
  <out>/results/<model>_predictions.csv    -> everything else
  <out>/results/summary.csv                -> model comparison

Examples:
  python visualization.py --out outputs_top50 --models bcnn
  python visualization.py --out outputs_top50 --models all --only curves compare
Figures are saved to <out>/figures/.
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALL_PLOTS = ["curves", "compare", "confusion", "per_class", "per_order",
             "confidence", "confused_pairs", "errors"]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    p.add_argument("--models", nargs="+", default=["all"],
                   help="model names or 'all' (every model with files in <out>)")
    p.add_argument("--only", nargs="+", choices=ALL_PLOTS, default=ALL_PLOTS)
    p.add_argument("--image-root", default="images", help="for the error gallery")
    p.add_argument("--n-errors", type=int, default=12)
    p.add_argument("--top-classes", type=int, default=30,
                   help="confusion matrix is limited to this many classes when there are more")
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


def find_models(out):
    names = set()
    wdir, rdir = Path(out, "weights"), Path(out, "results")
    if wdir.exists():
        names |= {d.name for d in wdir.iterdir() if (d / "history.csv").exists()}
    if rdir.exists():
        names |= {f.name[:-len("_predictions.csv")] for f in rdir.glob("*_predictions.csv")}
    return sorted(names)


def save(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print("saved", path)


def short(name, n=22):
    return name if len(name) <= n else name[:n - 1] + "…"


# ---------------------------------------------------------------- training
def plot_curves(models, out, fig_dir, dpi):
    hists = {}
    for m in models:
        f = Path(out, "weights", m, "history.csv")
        if f.exists():
            hists[m] = pd.read_csv(f)
    if not hists:
        print("curves: no history.csv found"); return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (m, h) in enumerate(hists.items()):
        c = f"C{i}"
        ax[0].plot(h["epoch"], h["train_loss"], c=c, ls="--", label=f"{m} train")
        ax[0].plot(h["epoch"], h["val_loss"], c=c, label=f"{m} val")
        ax[1].plot(h["epoch"], h["train_acc"], c=c, ls="--", label=f"{m} train")
        ax[1].plot(h["epoch"], h["val_acc"], c=c, label=f"{m} val")
        b = h["val_acc"].idxmax()
        ax[1].scatter(h["epoch"][b], h["val_acc"][b], c=c, marker="*", s=120, zorder=3)
    ax[0].set_title("Loss", fontsize=14)
    ax[0].set_xlabel("epoch", fontsize=14)
    ax[0].set_ylabel("cross-entropy", fontsize=14)

    ax[1].set_title("Accuracy (★ = best val)", fontsize=14)
    ax[1].set_xlabel("epoch", fontsize=14)
    ax[1].set_ylabel("accuracy", fontsize=14)
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=14)
    save(fig, fig_dir / "training_curves.png", dpi)


# ------------------------------------------------------------- model compare
def plot_compare(models, out, fig_dir, dpi, preds):
    f = Path(out, "results", "summary.csv")
    if f.exists():
        s = pd.read_csv(f)
        s = s[s["model"].isin(models)] if models else s
    else:  # rebuild from predictions
        s = pd.DataFrame([dict(model=m, top1=preds[m]["correct"].mean()) for m in preds])
    if s.empty:
        print("compare: no results"); return
    cols = [c for c in ("top1", "top5") if c in s.columns]
    x = np.arange(len(s)); w = .8 / len(cols)
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(s) + 2), 4.5))
    for i, c in enumerate(cols):
        bars = ax.bar(x + i * w - .4 + w / 2, s[c], w, label=c)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(s["model"])
    ax.set(ylim=(0, 1.08), ylabel="accuracy", title="Test accuracy by model")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    save(fig, fig_dir / "model_comparison.png", dpi)


# ---------------------------------------------------------- per-model plots
def confusion(df, top_n):
    classes = sorted(set(df["label"]) | set(df["pred"]))
    if len(classes) > top_n:  # keep the classes with the most errors
        err = df[~df["correct"]]
        cnt = pd.concat([err["label"], err["pred"]]).value_counts()
        classes = sorted(cnt.index[:top_n])
        df = df[df["label"].isin(classes) & df["pred"].isin(classes)]
        note = f" (top {top_n} most-confused classes)"
    else:
        note = ""
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes),) * 2)
    for t, p in zip(df["label"], df["pred"]):
        cm[idx[t], idx[p]] += 1
    return cm, classes, note


def plot_confusion(m, df, fig_dir, dpi, top_n):
    cm, classes, note = confusion(df, top_n)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(classes)
    s = min(max(7, n * .3), 20)
    fig, ax = plt.subplots(figsize=(s, s))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    fs = 8 if n <= 30 else 6
    ax.set_xticklabels([short(c) for c in classes], rotation=90, fontsize=fs)
    ax.set_yticklabels([short(c) for c in classes], fontsize=fs)
    ax.set(xlabel="predicted", ylabel="true", title=f"{m}: confusion matrix (row-normalised){note}")
    fig.colorbar(im, ax=ax, fraction=.046)
    save(fig, fig_dir / f"{m}_confusion.png", dpi)


def plot_per_class(m, df, fig_dir, dpi):
    acc = df.groupby("label")["correct"].mean().sort_values()
    n = len(acc)
    fig, ax = plt.subplots(figsize=(8, max(4, n * .16)))
    ax.barh(range(n), acc.values, color=plt.cm.RdYlGn(acc.values))
    ax.set_yticks(range(n)); ax.set_yticklabels(acc.index, fontsize=6 if n > 40 else 8)
    ax.axvline(df["correct"].mean(), c="k", ls="--", lw=1, label="overall")
    ax.set(xlim=(0, 1), xlabel="accuracy", title=f"{m}: accuracy per species"); ax.legend()
    save(fig, fig_dir / f"{m}_per_class.png", dpi)


def plot_per_order(m, df, fig_dir, dpi):
    df = df.assign(order=df["path"].map(lambda p: Path(str(p).replace("\\", "/")).parts[0]))
    g = df.groupby("order")["correct"].agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, max(3.5, len(g) * .35)))
    bars = ax.barh(g.index, g["mean"])
    ax.bar_label(bars, labels=[f"n={c}" for c in g["count"]], fontsize=7, padding=2)
    ax.set(xlim=(0, 1.12), xlabel="accuracy", title=f"{m}: accuracy per order")
    save(fig, fig_dir / f"{m}_per_order.png", dpi)


def plot_confidence(m, df, fig_dir, dpi):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 26)
    ax.hist(df.loc[df["correct"], "confidence"], bins, alpha=.7, label="correct")
    ax.hist(df.loc[~df["correct"], "confidence"], bins, alpha=.7, label="wrong")
    ax.set(xlabel="max softmax probability", ylabel="images", title=f"{m}: prediction confidence")
    ax.legend()
    save(fig, fig_dir / f"{m}_confidence.png", dpi)


def plot_confused_pairs(m, df, fig_dir, dpi, k=15):
    e = df[~df["correct"]]
    if e.empty:
        print(f"{m}: no errors, skipping confused pairs"); return
    c = e.groupby(["label", "pred"]).size().sort_values(ascending=False).head(k)[::-1]
    fig, ax = plt.subplots(figsize=(9, max(3, len(c) * .35)))
    ax.barh([f"{t}  →  {p}" for t, p in c.index], c.values)
    ax.set(xlabel="# images", title=f"{m}: most common confusions (true → predicted)")
    save(fig, fig_dir / f"{m}_confused_pairs.png", dpi)


def plot_errors(m, df, fig_dir, dpi, image_root, n):
    from PIL import Image
    e = df[~df["correct"]].sort_values("confidence", ascending=False).head(n)  # confident mistakes
    if e.empty:
        print(f"{m}: no errors to show"); return
    cols = 4; rows = int(np.ceil(len(e) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for a, (_, r) in zip(axes.ravel(), e.iterrows()):
        try:
            a.imshow(Image.open(os.path.join(image_root, r["path"])).convert("RGB"))
        except Exception:
            a.text(.5, .5, "image not found", ha="center")
        a.set_title(f"true: {short(r['label'], 26)}\npred: {short(r['pred'], 26)} ({r['confidence']:.2f})",
                    fontsize=12)
    fig.suptitle(f"{m}: most confident mistakes", y=1.0)
    save(fig, fig_dir / f"{m}_errors.png", dpi)


def main():
    a = get_args()
    models = find_models(a.out) if a.models == ["all"] else a.models
    if not models:
        raise SystemExit(f"No model outputs found under '{a.out}'")
    fig_dir = Path(a.out, "figures")
    print("models:", models)

    if "curves" in a.only:
        plot_curves(models, a.out, fig_dir, a.dpi)

    preds = {}
    for m in models:
        f = Path(a.out, "results", f"{m}_predictions.csv")
        if f.exists():
            preds[m] = pd.read_csv(f)
        else:
            print(f"[{m}] no predictions file (run test.py) - skipping result plots")

    if "compare" in a.only and preds:
        plot_compare(list(preds), a.out, fig_dir, a.dpi, preds)

    for m, df in preds.items():
        if "confusion" in a.only:       plot_confusion(m, df, fig_dir, a.dpi, a.top_classes)
        if "per_class" in a.only:       plot_per_class(m, df, fig_dir, a.dpi)
        if "per_order" in a.only:       plot_per_order(m, df, fig_dir, a.dpi)
        if "confidence" in a.only:      plot_confidence(m, df, fig_dir, a.dpi)
        if "confused_pairs" in a.only:  plot_confused_pairs(m, df, fig_dir, a.dpi)
        if "errors" in a.only:          plot_errors(m, df, fig_dir, a.dpi, a.image_root, a.n_errors)


if __name__ == "__main__":
    main()

# python visualization.py --out outputs_top100 --models bcnn --image-root images