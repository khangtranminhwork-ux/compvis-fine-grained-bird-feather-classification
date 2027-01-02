"""Exact McNemar tests between training setups (baseline, aug, aug + bg). Uses saved predictions only.

  python mcnemar_runs.py                 # clean test images
  python mcnemar_runs.py --robust        # also every robustness condition

Writes comparison/mcnemar_runs.csv. Safe to rerun; needs no GPU.
Columns: change_points = second run minus first run in top-1 (points);
fixed = images only the second run gets right; broken = images only the first gets right.
p_holm corrects for many tests: clean = one family of all model x pair tests;
robustness = one family per model x pair over all its conditions.
"""
import argparse
import glob
import math
import os

import pandas as pd

MODELS = ["resnet50", "efficientnet_b0", "bcnn", "swin_t"]


def key(path):
    return path.str.replace("\\", "/", regex=False).str.split("/").str[-1]


def mcnemar(a, b):
    """a, b: boolean Series of 'correct', same index."""
    fixed, broken = int((~a & b).sum()), int((a & ~b).sum())
    n = fixed + broken
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n) if n else 1.0
    return dict(n=len(a), top1_first=100 * a.mean(), top1_second=100 * b.mean(),
                change_points=100 * (b.mean() - a.mean()), fixed=fixed, broken=broken, p=p)


def holm(rows):
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        running = max(running, min(1.0, row["p"] * (len(rows) - rank)))
        row["p_holm"] = running
    return rows


def clean_correct(run, model):
    path = os.path.join(run, "results", f"{model}_predictions.csv")
    if not os.path.isfile(path):
        return None
    d = pd.read_csv(path)
    return pd.Series(d["correct"].astype(bool).values, index=key(d["path"]))


def robust_correct(run):
    """{condition: {model: Series}} from robustness/predictions/*.csv"""
    out = {}
    for path in glob.glob(os.path.join(run, "robustness", "predictions", "*.csv")):
        d = pd.read_csv(path)
        d["ok"] = d["label"].astype(str) == d["pred"].astype(str)
        out[os.path.basename(path)[:-4]] = {
            m: pd.Series(g["ok"].values, index=key(g["path"])) for m, g in d.groupby("model")}
    return out


def compare(a, b):
    if a is None or b is None:
        return None
    common = a.index.intersection(b.index)
    if len(common) < 0.9 * max(len(a), len(b)):
        return None  # not the same test images
    return mcnemar(a[common], b[common])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", nargs=3, default=["outputs_top100", "outputs_aug", "outputs_aug_bg"],
                   help="baseline, aug, aug + bg")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--robust", action="store_true")
    p.add_argument("--dest", default="comparison")
    args = p.parse_args()
    base, aug, bg = args.runs
    pairs = [(base, aug), (base, bg), (aug, bg)]
    name = lambda r: os.path.basename(os.path.normpath(r))

    rows = []
    family = []
    for first, second in pairs:
        for m in args.models:
            r = compare(clean_correct(first, m), clean_correct(second, m))
            if r:
                family.append(dict(condition="clean", model=m, first=name(first), second=name(second), **r))
    rows += holm(family)

    if args.robust:
        data = {r: robust_correct(r) for r in args.runs}
        for first, second in pairs:
            for m in args.models:
                family = []
                for cond in sorted((set(data[first]) & set(data[second])) - {"clean"}):
                    r = compare(data[first][cond].get(m), data[second][cond].get(m))
                    if r:
                        family.append(dict(condition=cond, model=m, first=name(first),
                                           second=name(second), **r))
                rows += holm(family)

    if not rows:
        raise SystemExit("No predictions found")
    table = pd.DataFrame(rows)
    table["significant"] = table["p_holm"] < 0.05
    os.makedirs(args.dest, exist_ok=True)
    path = os.path.join(args.dest, "mcnemar_runs.csv")
    table.to_csv(path, index=False, float_format="%.5g")
    show = table[table["condition"] == "clean"]
    print(show[["model", "first", "second", "top1_first", "top1_second", "change_points",
                "fixed", "broken", "p_holm", "significant"]].round(4).to_string(index=False))
    if args.robust:
        rb = table[table["condition"] != "clean"]
        summary = rb.groupby(["model", "first", "second"]).agg(
            tests=("p", "size"), better=("significant", lambda s: int(((rb.loc[s.index, "change_points"] > 0) & s).sum())),
            worse=("significant", lambda s: int(((rb.loc[s.index, "change_points"] < 0) & s).sum())))
        print("\nRobustness conditions with a significant change (Holm 0.05):")
        print(summary.to_string())
    print(f"\nSaved {path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
