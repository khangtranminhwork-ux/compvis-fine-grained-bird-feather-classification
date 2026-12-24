"""Compute macro-F1 etc. from the prediction CSVs written by test.py.
  python metrics.py --out outputs_top50 --models bcnn
Writes <out>/results/metrics.csv (and prints it)."""
import argparse
from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

p = argparse.ArgumentParser()
p.add_argument("--out", default="outputs")
p.add_argument("--models", nargs="+", default=["all"])
a = p.parse_args()

rd = Path(a.out, "results")
names = ([f.name[:-len("_predictions.csv")] for f in sorted(rd.glob("*_predictions.csv"))]
         if a.models == ["all"] else a.models)
rows = []
for m in names:
    d = pd.read_csv(rd / f"{m}_predictions.csv")
    y, h = d["label"].astype(str), d["pred"].astype(str)

    train_t_file = Path(a.out, "timer", m, "training_time.json")
    test_t_file = Path(a.out, "timer", m, "test_time.json")

    train_time = None
    test_ms_img = None

    if train_t_file.exists():
        with open(train_t_file) as f:
            train_time = json.load(f).get("formatted_time")

    if test_t_file.exists():
        with open(test_t_file) as f:
            test_ms_img = json.load(f).get("ms_per_image")

    rows.append(dict(model=m, n=len(d), accuracy=accuracy_score(y, h),
                     macro_f1=f1_score(y, h, average="macro", zero_division=0),
                     weighted_f1=f1_score(y, h, average="weighted", zero_division=0),
                     macro_precision=precision_score(y, h, average="macro", zero_division=0),
                     macro_recall=recall_score(y, h, average="macro", zero_division=0),
                     train_time=train_time,
                     test_ms_per_img=test_ms_img))
out = pd.DataFrame(rows)
out.to_csv(rd / "metrics.csv", index=False)
print(out.round(4).to_string(index=False))

# python metrics.py --out outputs_top100 --models bcnn
# python metrics.py --out outputs_top100 --models bcnn_fusion
# python metrics.py --out outputs_top100 --models resnet50
# python metrics.py --out outputs_top100 --models resnet50_fusion
# python metrics.py --out outputs_top100 --models efficientnet_b0 efficientnet_b0_fusion
# python metrics.py --out outputs_top100 --models efficientnet_b0 swin_t swin_t_fusion
