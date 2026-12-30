"""Exact McNemar tests: padding vs stretching, and fusion vs baseline in both.
Run from the repository root:  python compare_padding.py
Writes outputs_top100_pad/results/mcnemar.csv."""
import math

import pandas as pd

BACKBONES = ["bcnn", "efficientnet_b0", "resnet50", "swin_t"]
STRETCHED, PADDED = "outputs_top100", "outputs_top100_pad"


def correct(out, model):
    d = pd.read_csv(f"{out}/results/{model}_predictions.csv")
    name = d["path"].str.replace("\\", "/").str.split("/").str[-1]
    return pd.Series(d["correct"].astype(bool).values, index=name).sort_index()


def mcnemar(a, b):
    assert a.index.equals(b.index), "the two runs used different test images"
    fixed, broken = int((~a & b).sum()), int((a & ~b).sum())
    n = fixed + broken
    p = 2 * sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n if n else 1.0
    return dict(change_points=round(100 * (b.mean() - a.mean()), 2),
                fixed=fixed, broken=broken, p=min(1.0, p))


def holm(rows):
    """Holm correction within one family of comparisons."""
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        running = max(running, min(1.0, row["p"] * (len(rows) - rank)))
        row["p_holm"] = running
    return rows


models = [m + s for m in BACKBONES for s in ("", "_fusion")]
table = holm([dict(comparison="padding_vs_stretched", model=m,
                   **mcnemar(correct(STRETCHED, m), correct(PADDED, m))) for m in models])
for out, label in ((STRETCHED, "fusion_stretched"), (PADDED, "fusion_padded")):
    table += holm([dict(comparison=label, model=m,
                        **mcnemar(correct(out, m), correct(out, m + "_fusion")))
                   for m in BACKBONES])
result = pd.DataFrame(table)
result.to_csv(f"{PADDED}/results/mcnemar.csv", index=False)
print(result.to_string(index=False))
