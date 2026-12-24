"""Train/test duplicate check: exact bytes (MD5) and 256-bit difference hash.

Run from the repository root:  python check_duplicates.py
"""
import hashlib
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

THRESHOLD = 20  # maximum Hamming distance counted as near-identical

index = {f: os.path.join(d, f) for d, _, files in os.walk("images") for f in files}
train = pd.read_csv("data/train_top_100_species.csv").filename
test = pd.read_csv("data/test_top_100_species.csv").filename


def md5(name):
    with open(index[name], "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def dhash(name):
    with Image.open(index[name]) as im:
        gray = ImageOps.exif_transpose(im).convert("L").resize((17, 16), Image.LANCZOS)
    a = np.asarray(gray, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


train_md5 = {md5(n) for n in train}
print("byte-identical test images:", sum(md5(n) in train_md5 for n in test))

A = np.array([dhash(n) for n in train], np.float32)
B = np.array([dhash(n) for n in test], np.float32)
dist = B @ (1 - A).T + (1 - B) @ A.T
nearest = dist.min(axis=1)
print(f"test images within distance {THRESHOLD}:", int((nearest <= THRESHOLD).sum()))

print("closest pairs (test, train, distance):")
for i in np.argsort(nearest)[:5]:
    print(" ", test[i], train[dist[i].argmin()], int(nearest[i]))
