"""Make figures from the intermediate files written by train.py and test.py.
Needs no torch / GPU: it only reads CSV/JSON files (and images for the error gallery).

  <out>/weights/<model>/history.csv        -> training curves
  <out>/results/<model>_predictions.csv    -> accuracy, errors, calibration
  <out>/results/summary.csv                -> top-5, inference time
  <out>/timer/<model>/training_time.json   -> training time

Figures go to <out>/figures/compare/ (all models together) and
<out>/figures/<model>/ (one model each).

Examples:
  python visualization.py --out outputs_top100
  python visualization.py --out outputs_top100 --only compare
  python visualization.py --out outputs_top100 --models resnet50 swin_t --font-scale 1.2
"""
import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support

MODEL_PLOTS = ["curves", "confusion", "per_class", "per_order",
               "confidence", "confused_pairs", "errors"]

# backbone parameters (without classifier) and feature size fed to the classifier
ARCH = {"bcnn": (14_714_688, 512 * 512), "resnet50": (23_508_032, 2048),
        "efficientnet_b0": (4_007_548, 1280), "swin_t": (27_519_354, 768)}
FAMILY_COLORS = {"bcnn": "#D55E00", "resnet50": "#0072B2",
                 "efficientnet_b0": "#009E73", "swin_t": "#AA4499"}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--only", nargs="+", choices=["compare"] + MODEL_PLOTS,
                   default=["compare"] + MODEL_PLOTS)
    p.add_argument("--image-root", default="images", help="for the error gallery")
    p.add_argument("--n-errors", type=int, default=12)
    p.add_argument("--top-classes", type=int, default=20,
                   help="classes shown in confusion matrices / hardest-species plot")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--font-scale", type=float, default=1.0)
    p.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def set_style(scale):
    s = lambda v: v * scale
    plt.rcParams.update({
        "font.size": s(20), "axes.titlesize": s(24), "axes.titleweight": "bold",
        "axes.labelsize": s(18), "xtick.labelsize": s(18), "ytick.labelsize": s(18),
        "legend.fontsize": s(18), "figure.titlesize": s(24), "figure.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def fs(v):
    """Font size relative to the base size (follows --font-scale)."""
    return plt.rcParams["font.size"] * v / 16


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=ARGS.dpi, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def fig_path(folder, name):
    return Path(ARGS.out, "figures", folder, f"{name}.{ARGS.format}")


def short(name, n=28):
    return name if len(name) <= n else name[:n - 1] + "…"


def family(m):
    return m.replace("_fusion", "")


def color(m):
    return FAMILY_COLORS.get(family(m), "#555555")


def marker(m):
    return "D" if m.endswith("_fusion") else "o"


def order_of(path):
    return str(path).replace("\\", "/").split("/")[0]


# ------------------------------------------------------------------ loading
def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def find_models(out):
    names = {f.name[:-len("_predictions.csv")] for f in Path(out, "results").glob("*_predictions.csv")}
    names |= {f.parent.name for f in Path(out, "weights").glob("*/history.csv")}
    return sorted(names, key=lambda m: (family(m), m.endswith("_fusion")))


def param_count(m, n_classes):
    """Parameters in millions."""
    wdir = Path(ARGS.out, "weights", m)
    if family(m) in ARCH:
        backbone, dim = ARCH[family(m)]
        dim += read_json(wdir / "model_config.json").get("handcrafted_dim", 0)
        return (backbone + (dim + 1) * n_classes) / 1e6
    weights = wdir / "best.pt"                     # unknown model: estimate from file
    return weights.stat().st_size / 4e6 if weights.exists() else np.nan


def load_predictions(models):
    preds = {}
    for m in models:
        f = Path(ARGS.out, "results", f"{m}_predictions.csv")
        if f.exists():
            d = pd.read_csv(f)
            d["label"], d["pred"] = d["label"].astype(str), d["pred"].astype(str)
            d["correct"] = d["label"] == d["pred"]
            preds[m] = d.sort_values("path").reset_index(drop=True)
        else:
            print(f"[{m}] no predictions file (run test.py) - skipping result plots")
    return preds


def calibration(df, n_bins=15):
    conf, corr = df["confidence"].to_numpy(), df["correct"].to_numpy(float)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    acc = np.bincount(idx, corr, n_bins) / np.maximum(count, 1)
    avg = np.bincount(idx, conf, n_bins) / np.maximum(count, 1)
    ece = float(np.sum(count * np.abs(acc - avg)) / count.sum())
    return acc, avg, count, ece


def build_table(preds):
    f = Path(ARGS.out, "results", "summary.csv")
    summary = pd.read_csv(f).set_index("model") if f.exists() else pd.DataFrame()
    rows = []
    for m, d in preds.items():
        p, r, f1, _ = precision_recall_fscore_support(
            d["label"], d["pred"], average="macro", zero_division=0)
        get = lambda col: summary.loc[m, col] if m in summary.index and col in summary else np.nan
        t = read_json(Path(ARGS.out, "timer", m, "training_time.json")).get("total_seconds", np.nan)
        rows.append(dict(model=m, top1=d["correct"].mean(), top5=get("top5"), macro_f1=f1,
                         macro_precision=p, macro_recall=r, ece=calibration(d)[3],
                         errors=int((~d["correct"]).sum()),
                         params_M=param_count(m, d["label"].nunique()),
                         ms_per_img=get("ms_per_image"), train_min=t / 60))
    return pd.DataFrame(rows).set_index("model")


# ------------------------------------------------------------- statistics
def macro_f1_fast(y, h, k):
    tp = np.bincount(y[y == h], minlength=k)
    denom = np.bincount(y, minlength=k) + np.bincount(h, minlength=k)
    return np.mean(2 * tp[denom > 0] / denom[denom > 0])


def bootstrap(preds):
    """Resample test images; the same resamples are used for every model (paired)."""
    first = next(iter(preds.values()))
    for m, d in preds.items():
        if not d["path"].equals(first["path"]):
            raise SystemExit(f"{m} was tested on different images; re-run test.py with one test CSV")
    classes = sorted(set().union(*[set(d["label"]) | set(d["pred"]) for d in preds.values()]))
    code = {c: i for i, c in enumerate(classes)}
    y = first["label"].map(code).to_numpy()
    hs = {m: d["pred"].map(code).to_numpy() for m, d in preds.items()}
    rng = np.random.default_rng(0)
    out = {m: np.empty((ARGS.bootstrap, 2)) for m in preds}
    for b in range(ARGS.bootstrap):
        i = rng.integers(0, len(y), len(y))
        for m, h in hs.items():
            out[m][b] = (h[i] == y[i]).mean(), macro_f1_fast(y[i], h[i], len(classes))
    return out


def mcnemar(a, b):
    """Exact McNemar test on two boolean 'correct' arrays. Returns (only_a, only_b, p)."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return only_a, only_b, binomtest(only_a, n, 0.5).pvalue if n else 1.0


def holm(p):
    """Holm correction for testing many pairs at once."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


# ---------------------------------------------------------- shared figures
def cmp_leaderboard(table, boot):
    order = table["top1"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(18, 1.5 + .75 * len(order)), sharey=True)
    for ax, (col, j, title) in zip(axes, [("top1", 0, "Top-1 accuracy"), ("macro_f1", 1, "Macro-F1")]):
        for y, m in enumerate(order):
            lo, hi = np.percentile(boot[m][:, j], [2.5, 97.5]) * 100
            v = table.loc[m, col] * 100
            ax.plot([lo, hi], [y, y], color=color(m), lw=4, alpha=.45)
            ax.plot(v, y, marker(m), color=color(m), ms=13)
            ax.annotate(f"{v:.2f}", (v, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=fs(14))
        ax.set(title=title, xlabel="% (axis does not start at 0)")
        ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].set_ylim(-.6, len(order) - .2)
    fig.suptitle("Test performance with 95% bootstrap intervals   (◆ = fusion)")
    fig.tight_layout()
    save(fig, fig_path("compare", "01_leaderboard"))


def cmp_fusion(preds, boot):
    pairs = [(m[:-len("_fusion")], m) for m in preds if m.endswith("_fusion") and m[:-len("_fusion")] in preds]
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(19, 2.5 + 1.1 * len(pairs)), sharey=True,
                             gridspec_kw={"width_ratios": [1.2, 1]})
    lim = 1
    for y, (base, fus) in enumerate(pairs):
        a, b = preds[base]["correct"].to_numpy(), preds[fus]["correct"].to_numpy()
        lost, gained, p = mcnemar(a, b)
        diff = (b.mean() - a.mean()) * 100
        lo, hi = np.percentile(boot[fus][:, 0] - boot[base][:, 0], [2.5, 97.5]) * 100
        axes[0].plot([lo, hi], [y, y], color=color(base), lw=5, alpha=.45)
        axes[0].plot(diff, y, "D", color=color(base), ms=13)
        axes[0].annotate(f"{diff:+.2f} pts   p={p:.3f}", (diff, y), xytext=(0, 12),
                         textcoords="offset points", ha="center")
        axes[1].barh(y, gained, color="#2A9D5C")
        axes[1].barh(y, -lost, color="#C8473B")
        axes[1].text(gained + 1, y, f"+{gained}", va="center")
        axes[1].text(-lost - 1, y, f"−{lost}", va="center", ha="right")
        lim = max(lim, gained, lost)
    axes[0].axvline(0, color="k", ls="--", lw=1.5)
    axes[0].set_yticks(range(len(pairs)), [b for b, _ in pairs])
    axes[0].set_ylim(-.6, len(pairs) - .3)
    axes[0].set(title="Change in top-1 (fusion − base)", xlabel="points, 95% interval (p = McNemar, uncorrected)")
    axes[1].axvline(0, color="k", lw=1)
    axes[1].set(xlim=(-lim * 1.35, lim * 1.35), title="Images fixed vs. broken by fusion",
                xlabel="← broken        fixed →")
    fig.suptitle("Do handcrafted features help?")
    fig.tight_layout()
    save(fig, fig_path("compare", "02_fusion_effect"))


def cmp_significance(preds, table):
    order = list(table["top1"].sort_values(ascending=False).index)
    pairs = list(combinations(order, 2))
    if not pairs:
        return
    res = [mcnemar(preds[a]["correct"].to_numpy(), preds[b]["correct"].to_numpy()) for a, b in pairs]
    adj = holm([r[2] for r in res])
    pd.DataFrame([dict(model_a=a, model_b=b, only_a_correct=r[0], only_b_correct=r[1],
                       p_raw=r[2], p_holm=q) for (a, b), r, q in zip(pairs, res, adj)]
                 ).to_csv(fig_path("compare", "pairwise_tests").with_suffix(".csv"), index=False)
    n = len(order)
    diff, pm = np.full((n, n), np.nan), np.ones((n, n))
    for (a, b), q in zip(pairs, adj):
        i, j = order.index(a), order.index(b)
        diff[i, j] = (table.loc[a, "top1"] - table.loc[b, "top1"]) * 100
        diff[j, i] = -diff[i, j]
        pm[i, j] = pm[j, i] = q

    # 1. Slightly larger figure size to give cells breathing room
    fig, ax = plt.subplots(figsize=(3 + 1.65 * n, 2 + 1.25 * n))
    lim = np.nanmax(np.abs(diff)) or 1
    im = ax.imshow(diff, cmap="RdBu", vmin=-lim, vmax=lim)

    for i in range(n):
        for j in range(n):
            if i != j:
                sig = pm[i, j] < .05
                # 2. Use a fixed fontsize (11 or 12) so it fits inside the square
                text = f"{diff[i, j]:+.2f}\n*" if sig else f"{diff[i, j]:+.2f}"
                ax.text(j, i, text, ha="center", va="center",
                        fontsize=fs(13.5), fontweight="bold" if sig else "normal",
                        color="white" if abs(diff[i, j]) > .65 * lim else "black")

    # 3. Explicit tick font sizes so labels don't crowd
    ax.set_xticks(range(n), order, rotation=40, ha="right", fontsize=17)
    ax.set_yticks(range(n), order, fontsize=17)
    ax.set_title("Top-1 difference, row − column (points)\n* = significant (McNemar, Holm p < 0.05)", fontsize=20)

    cbar = fig.colorbar(im, ax=ax, fraction=.046, pad=0.04)
    cbar.set_label("points", fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    fig.tight_layout()
    save(fig, fig_path("compare", "03_pairwise_significance"))


def cmp_tradeoff(table):
    panels = [(c, t) for c, t in [("ms_per_img", "test time (ms / image)"),
                                  ("params_M", "parameters (millions)"),
                                  ("train_min", "training time (minutes)")]
              if table[c].notna().sum() >= 2]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 8.5), squeeze=False, sharey=True)
    area = lambda v: 400 + 25 * np.nan_to_num(v, nan=10)
    ids = {m: i + 1 for i, m in enumerate(table["top1"].sort_values(ascending=False).index)}
    for ax, (col, label) in zip(axes[0], panels):
        d = table.dropna(subset=[col])
        for m, r in d.iterrows():
            ax.scatter(r[col], r["top1"] * 100, s=area(r["params_M"]), marker=marker(m),
                       color=color(m), alpha=.55, edgecolor="black")
            ax.text(r[col], r["top1"] * 100, str(ids[m]), ha="center", va="center",
                    fontsize=fs(14), fontweight="bold")
        title = label if len(d) == len(table) else f"{label}\n({len(d)} of {len(table)} models have data)"
        ax.set_xlabel(title)
        ax.margins(.18)
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel("top-1 accuracy (%)")
    keys = [Line2D([], [], ls="", marker=marker(m), color=color(m), ms=12,
                   label=f"{i}. {m}  ({table.loc[m, 'params_M']:.1f}M)") for m, i in ids.items()]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.5, 0), ncol=min(3, len(panels)))
    fig.suptitle("Accuracy vs. cost   (up-left is better; bigger marker = bigger model)")
    fig.tight_layout()
    save(fig, fig_path("compare", "04_accuracy_vs_cost"))


def cmp_cost(table):
    cols = [(c, t, f) for c, t, f in [("params_M", "Parameters (M)", "{:.1f}"),
                                      ("ms_per_img", "Test time (ms / image)", "{:.1f}"),
                                      ("train_min", "Training time (min)", "{:.0f}")]
            if table[c].notna().any()]
    order = table["top1"].sort_values().index
    fig, axes = plt.subplots(1, len(cols), figsize=(7 * len(cols), 2 + .65 * len(order)),
                             sharey=True, squeeze=False)
    for ax, (c, title, form) in zip(axes[0], cols):
        for y, m in enumerate(order):
            v = table.loc[m, c]
            if np.isnan(v):
                ax.text(0, y, " no data", va="center", color="gray")
                continue
            ax.barh(y, v, color=color(m), hatch="//" if m.endswith("_fusion") else None,
                    edgecolor="white")
            ax.text(v, y, " " + form.format(v), va="center")
        ax.set_title(title)
        ax.margins(x=.18)
    axes[0][0].set_yticks(range(len(order)), order)
    fig.suptitle("Cost of each model (most accurate at the top, hatched = fusion)")
    fig.tight_layout()
    save(fig, fig_path("compare", "05_cost"))


def cmp_table(table):
    spec = [("top1", "Top-1 %", 100, True), ("top5", "Top-5 %", 100, True),
            ("macro_f1", "Macro-F1 %", 100, True), ("errors", "Errors", 1, False),
            ("ece", "ECE %", 100, False), ("params_M", "Params M", 1, False),
            ("ms_per_img", "ms/img", 1, False), ("train_min", "Train min", 1, False)]
    spec = [s for s in spec if table[s[0]].notna().any()]
    t = table.sort_values("top1", ascending=False)
    shade = np.full((len(t), len(spec)), np.nan)
    for j, (c, _, _, higher) in enumerate(spec):
        v = t[c].to_numpy(float)
        x = (v - np.nanmin(v)) / ((np.nanmax(v) - np.nanmin(v)) or 1)
        shade[:, j] = x if higher else 1 - x
    fig, ax = plt.subplots(figsize=(4 + 1.7 * len(spec), 1.8 + .7 * len(t)))
    ax.imshow(shade, cmap="Greens", vmin=0, vmax=1.6, aspect="auto")
    for i, m in enumerate(t.index):
        for j, (c, _, mult, _) in enumerate(spec):
            v = t.loc[m, c] * mult
            best = shade[i, j] == 1
            text = "–" if np.isnan(v) else f"{v:.0f}" if c in ("errors", "train_min") else f"{v:.2f}" if mult == 100 else f"{v:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontweight="bold" if best else "normal")
    ax.set_xticks(range(len(spec)), [s[1] for s in spec])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)), t.index)
    ax.tick_params(length=0)
    ax.set_title("All metrics (bold = best in column)", pad=45)
    fig.tight_layout()
    save(fig, fig_path("compare", "06_metrics_table"))


def cmp_errors(preds, table):
    order = list(table["top1"].sort_values(ascending=False).index)
    wrong = np.stack([~preds[m]["correct"].to_numpy() for m in order])
    n = len(order)
    fig, ax = plt.subplots(1, 2, figsize=(22, 2 + 1.0 * n), gridspec_kw={"width_ratios": [1, 1.15]})
    counts = np.bincount(wrong.sum(0), minlength=n + 1)[1:]
    bars = ax[0].bar(range(1, n + 1), counts, color="#607D8B")
    ax[0].bar_label(bars)
    ax[0].set(title="How many models miss the same image?", xlabel="number of models wrong",
              ylabel="images", xticks=range(1, n + 1))
    share = np.array([[(a & b).sum() / max(a.sum(), 1) for b in wrong] for a in wrong]) * 100
    im = ax[1].imshow(share, cmap="Oranges", vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            ax[1].text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=fs(14),
                       color="white" if share[i, j] > 60 else "black")
    ax[1].set_xticks(range(n), order, rotation=40, ha="right")
    ax[1].set_yticks(range(n), order)
    ax[1].set_title("% of row model’s errors\nalso made by column model")
    fig.colorbar(im, ax=ax[1], fraction=.046)
    fig.tight_layout()
    save(fig, fig_path("compare", "07_error_overlap"))


def heatmap(values, rows, cols, title, path):
    fig, ax = plt.subplots(figsize=(5 + 1.25 * len(cols), 2.5 + .55 * len(rows)))
    vmin = np.floor(np.nanmin(values) / 10) * 10
    im = ax.imshow(values, cmap="RdYlGn", vmin=vmin, vmax=100, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = values[i, j]
            dark = (v - vmin) / max(100 - vmin, 1)
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=fs(14),
                    color="white" if dark < .18 or dark > .87 else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title, pad=15)
    fig.colorbar(im, ax=ax, fraction=.03, label="%")
    fig.tight_layout()
    save(fig, path)


def cmp_species_and_orders(preds, table):
    order = list(table["top1"].sort_values(ascending=False).index)
    acc = pd.DataFrame({m: preds[m].groupby("label")["correct"].mean() * 100 for m in order})
    n_img = preds[order[0]]["label"].value_counts()
    hard = acc.mean(axis=1).sort_values().head(ARGS.top_classes).index
    heatmap(acc.loc[hard].to_numpy(), [f"{short(s)}  (n={n_img[s]})" for s in hard], order,
            f"Accuracy on the {len(hard)} hardest species", fig_path("compare", "08_hardest_species"))
    by = pd.DataFrame({m: preds[m].groupby(preds[m]["path"].map(order_of))["correct"].mean() * 100
                       for m in order})
    n_ord = preds[order[0]]["path"].map(order_of).value_counts()
    by = by.loc[n_ord.index]
    heatmap(by.to_numpy(), [f"{o}  (n={n_ord[o]})" for o in by.index], order,
            "Accuracy per order", fig_path("compare", "09_per_order"))


def cmp_calibration(preds):
    cols = min(4, len(preds))
    rows = int(np.ceil(len(preds) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 5.5 * rows), squeeze=False,
                             sharex=True, sharey=True)
    for ax in axes.ravel()[len(preds):]:
        ax.axis("off")
    for ax, (m, d) in zip(axes.ravel(), preds.items()):
        acc, avg, count, ece = calibration(d)
        keep = count >= 10
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(avg[keep], acc[keep], marker=marker(m), color=color(m), lw=3, ms=9)
        ax.set(title=f"{m}\nECE {ece * 100:.1f}%", xlim=(0, 1), ylim=(0, 1.03))
        ax.grid(alpha=.3)
    fig.supxlabel("confidence")
    fig.supylabel("accuracy")
    fig.suptitle("Calibration (dashed = perfect; above the line = under-confident)")
    fig.tight_layout()
    save(fig, fig_path("compare", "10_calibration"))


def load_histories(models):
    out = {}
    for m in models:
        f = Path(ARGS.out, "weights", m, "history.csv")
        if f.exists():
            out[m] = pd.read_csv(f)
    return out


def cmp_curves(hists):
    if not hists:
        print("curves: no history.csv found")
        return
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    for m, h in hists.items():
        style = dict(color=color(m), ls="--" if m.endswith("_fusion") else "-", lw=2.5, label=m)
        axes[0, 0].plot(h["epoch"], h["val_acc"] * 100, **style)
        axes[0, 1].plot(h["epoch"], h["val_loss"], **style)
        axes[1, 0].plot(h["epoch"], h["val_acc"] * 100, **style)
        axes[1, 1].plot(h["epoch"], (h["train_acc"] - h["val_acc"]) * 100, **style)
    last = pd.concat([h.tail(max(2, len(h) // 2)) for h in hists.values()])["val_acc"] * 100
    n_ep = max(h["epoch"].max() for h in hists.values())
    axes[1, 0].set(xlim=(n_ep // 2, n_ep), ylim=(last.min() - .5, last.max() + .5))
    for ax, title, ylab in zip(axes.ravel(),
                               ["Validation accuracy", "Validation loss",
                                "Validation accuracy, second half (zoomed)", "Overfitting gap"],
                               ["%", "cross-entropy", "%", "train − val accuracy (points)"]):
        ax.set(title=title, xlabel="epoch", ylabel=ylab)
        ax.grid(alpha=.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 0), ncol=4)
    fig.suptitle("Training, all models (dashed = fusion)")
    fig.tight_layout()
    save(fig, fig_path("compare", "11_training_curves"))


# --------------------------------------------------------- per-model figures
def plot_curves(m, h):
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5))
    b = h["val_acc"].idxmax()
    for a, key, mult, ylab in [(ax[0], "loss", 1, "cross-entropy"), (ax[1], "acc", 100, "accuracy (%)")]:
        a.plot(h["epoch"], h[f"train_{key}"] * mult, "--", color=color(m), lw=2.5, label="train")
        a.plot(h["epoch"], h[f"val_{key}"] * mult, color=color(m), lw=3, label="validation")
        a.axvline(h["epoch"][b], color="gray", ls=":", label=f"best epoch ({h['epoch'][b]})")
        a.set(xlabel="epoch", ylabel=ylab)
        a.grid(alpha=.3)
        a.legend()
    ax[0].set_title("Loss")
    ax[1].set_title(f"Accuracy (best val {h['val_acc'][b] * 100:.2f}%)")
    fig.suptitle(m)
    fig.tight_layout()
    save(fig, fig_path(m, "training_curves"))


def plot_confusion(m, df):
    err = df[~df["correct"]]
    counts = pd.concat([err["label"], err["pred"]]).value_counts()
    classes = sorted(counts.index[:ARGS.top_classes])
    if not classes:
        return
    cm = pd.crosstab(df["label"], df["pred"]).reindex(index=classes, columns=classes, fill_value=0)
    total = df["label"].value_counts().reindex(classes)
    frac = cm.div(total, axis=0).to_numpy()
    n = len(classes)
    size = max(9, .65 * n)
    fig, ax = plt.subplots(figsize=(size + 3, size + 1))
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm.iat[i, j]:
                ax.text(j, i, int(cm.iat[i, j]), ha="center", va="center", fontsize=fs(13),
                        color="white" if frac[i, j] > .55 else "black")
    ax.set_xticks(range(n), [short(c, 24) for c in classes], rotation=60, ha="right", fontsize=fs(13))
    ax.set_yticks(range(n), [short(c, 24) for c in classes], fontsize=fs(13))
    ax.set(xlabel="predicted", ylabel="true")
    ax.set_title(f"{m}: {n} most-confused species\n(numbers = images, colour = share of true class)")
    fig.colorbar(im, ax=ax, fraction=.046, label="share of all images of the true species")
    fig.tight_layout()
    save(fig, fig_path(m, "confusion"))


def plot_per_class(m, df):
    classes = sorted(df["label"].unique())
    p, r, f1, n = precision_recall_fscore_support(df["label"], df["pred"], labels=classes, zero_division=0)
    t = pd.DataFrame(dict(species=classes, precision=p, recall=r, f1=f1, n=n)).sort_values("f1")
    t.to_csv(fig_path(m, "per_class").parent.joinpath("per_class.csv"), index=False)
    pages = [t.iloc[i:i + 25] for i in range(0, len(t), 25)]
    xmin = max(0, np.floor(t[["precision", "recall", "f1"]].min().min() * 10) / 10 - .05)
    for k, page in enumerate(pages, 1):
        fig, ax = plt.subplots(figsize=(13, 2.5 + .5 * len(page)))
        y = np.arange(len(page))
        ax.hlines(y, page[["precision", "recall"]].min(axis=1), page[["precision", "recall"]].max(axis=1),
                  color="lightgray", lw=4)
        ax.scatter(page["precision"], y, marker="<", s=90, color="#0072B2", label="precision")
        ax.scatter(page["recall"], y, marker=">", s=90, color="#D55E00", label="recall")
        ax.scatter(page["f1"], y, marker="o", s=110, color="black", label="F1")
        ax.set_yticks(y, [f"{short(s)}  (n={c})" for s, c in zip(page["species"], page["n"])])
        ax.set(xlim=(xmin, 1.02), ylim=(len(page) - .4, -.6), xlabel="score")
        ax.grid(axis="x", alpha=.3)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
        ax.set_title(f"{m}: per species, worst first ({k}/{len(pages)})", pad=45)
        fig.tight_layout()
        save(fig, fig_path(m, f"per_class_{k}"))


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def plot_per_order(m, df):
    g = df.groupby(df["path"].map(order_of))["correct"].agg(["sum", "count", "mean"]).sort_values("mean")
    lo, hi = wilson(g["sum"], g["count"])
    fig, ax = plt.subplots(figsize=(13, 2.5 + .55 * len(g)))
    y = np.arange(len(g))
    ax.hlines(y, lo * 100, hi * 100, color=color(m), lw=5, alpha=.4)
    ax.plot(g["mean"] * 100, y, "o", color=color(m), ms=12)
    for i, r in enumerate(g.itertuples()):
        ax.text(101.5, i, f"{r.mean * 100:.1f}%  ({int(r.sum)}/{r.count})", va="center", fontsize=fs(14))
    ax.axvline(df["correct"].mean() * 100, color="k", ls="--", label="overall")
    ax.set_yticks(y, g.index)
    left = np.floor(lo.min() * 20) * 5
    ax.set(xlim=(left, 101), xlabel="accuracy (%), 95% interval")
    ax.set_title(f"{m}: accuracy per order")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    save(fig, fig_path(m, "per_order"))


def plot_confidence(m, df):
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.5))
    bins = np.linspace(0, 1, 21)
    for flag, c, label in [(True, "#2A9D5C", "correct"), (False, "#C8473B", "wrong")]:
        v = df.loc[df["correct"] == flag, "confidence"]
        ax[0].hist(v, bins, color=c, alpha=.65, label=f"{label} (n={len(v)})")
    ax[0].set(yscale="log", xlabel="confidence", ylabel="images (log scale)", title="Confidence")
    ax[0].legend()
    acc, avg, count, ece = calibration(df)
    keep = count > 0
    ax[1].plot([0, 1], [0, 1], "k--")
    ax[1].plot(avg[keep], acc[keep], "-", color=color(m), lw=2)
    ax[1].scatter(avg[keep], acc[keep], s=30 + 400 * count[keep] / count.max(), color=color(m))
    ax[1].set(xlabel="confidence", ylabel="accuracy", title=f"Reliability (ECE {ece * 100:.1f}%)")
    s = df.sort_values("confidence", ascending=False)["correct"].to_numpy()
    cover = np.arange(1, len(s) + 1) / len(s)
    start = len(s) // 20
    ax[2].plot(cover[start:] * 100, np.cumsum(s)[start:] / np.arange(1, len(s) + 1)[start:] * 100,
               color=color(m), lw=3)
    ax[2].set(xlabel="% of images kept (most confident first)", ylabel="accuracy on kept (%)",
              title="If unsure cases are rejected")
    for a in ax:
        a.grid(alpha=.3)
    fig.suptitle(m)
    fig.tight_layout()
    save(fig, fig_path(m, "confidence"))


def plot_confused_pairs(m, df, k=15):
    e = df[~df["correct"]]
    if e.empty:
        return
    c = e.groupby(["label", "pred"]).size().sort_values(ascending=False).head(k)
    total = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(15, 2.5 + .6 * len(c)))
    bars = ax.barh([f"{short(t)}  →  {short(p)}" for t, p in c.index], c.values, color=color(m))
    ax.bar_label(bars, padding=4, labels=[f"{v}  ({v / total[t] * 100:.0f}% of {total[t]})"
                                          for (t, _), v in c.items()])
    ax.invert_yaxis()
    ax.margins(x=.22)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set(xlabel="images", title=f"{m}: most common confusions (true → predicted)")
    fig.tight_layout()
    save(fig, fig_path(m, "confused_pairs"))


def plot_errors(m, df):
    from PIL import Image
    e = df[~df["correct"]].sort_values("confidence", ascending=False).head(ARGS.n_errors)
    if e.empty:
        return
    cols = 4
    rows = int(np.ceil(len(e) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5.6), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for a, (_, r) in zip(axes.ravel(), e.iterrows()):
        try:
            rel = str(r["path"]).replace("\\", "/")
            a.imshow(Image.open(os.path.join(ARGS.image_root, rel)).convert("RGB"))
        except OSError:
            a.text(.5, .5, "image not found", ha="center")
        a.set_title(f"true: {short(r['label'])}\npred: {short(r['pred'])}\nconfidence {r['confidence']:.2f}",
                    fontsize=fs(16))
    fig.suptitle(f"{m}: most confident mistakes")
    fig.tight_layout()
    save(fig, fig_path(m, "errors"))


def main():
    models = find_models(ARGS.out) if ARGS.models == ["all"] else ARGS.models
    if not models:
        raise SystemExit(f"No model outputs found under '{ARGS.out}'")
    set_style(ARGS.font_scale)
    print("models:", models)
    preds = load_predictions(models)
    hists = load_histories(models)

    if "compare" in ARGS.only:
        fig_path("compare", "x").parent.mkdir(parents=True, exist_ok=True)
        if preds:
            table = build_table(preds)
            table.to_csv(fig_path("compare", "comparison_table").with_suffix(".csv"))
            boot = bootstrap(preds)
            cmp_leaderboard(table, boot)
            cmp_fusion(preds, boot)
            cmp_significance(preds, table)
            cmp_tradeoff(table)
            cmp_cost(table)
            cmp_table(table)
            cmp_errors(preds, table)
            cmp_species_and_orders(preds, table)
            cmp_calibration(preds)
        cmp_curves(hists)

    for m in models:
        fig_path(m, "x").parent.mkdir(parents=True, exist_ok=True)
        if "curves" in ARGS.only and m in hists:
            plot_curves(m, hists[m])
        if m not in preds:
            continue
        for name, func in [("confusion", plot_confusion), ("per_class", plot_per_class),
                           ("per_order", plot_per_order), ("confidence", plot_confidence),
                           ("confused_pairs", plot_confused_pairs), ("errors", plot_errors)]:
            if name in ARGS.only:
                func(m, preds[m])


if __name__ == "__main__":
    ARGS = get_args()
    main()

# python visualization.py --out outputs_top100 --image-root images
