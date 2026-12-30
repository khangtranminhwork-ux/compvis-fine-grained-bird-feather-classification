import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from PIL import ImageOps

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Letterbox:
    def __init__(self, size, fill="white"):
        self.size = (size, size)
        self.fill = fill

    def __call__(self, img):
        return ImageOps.pad(img, self.size, color=self.fill, centering=(0.5, 0.5))

def get_transforms(img_size, train, padding=False):
    def resize(size):
        return Letterbox(size) if padding else T.Resize((size, size))

    if train:
        ops = [resize(img_size + img_size // 8), T.RandomCrop(img_size), T.RandomHorizontalFlip()]
    else:
        ops = [resize(img_size)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])

_INDEX_CACHE = {}


def index_images(image_root):
    """Map filename -> path relative to image_root, by scanning the folder once."""
    if image_root not in _INDEX_CACHE:
        idx = {}
        for dp, _, files in os.walk(image_root):
            for f in files:
                idx[f] = os.path.relpath(os.path.join(dp, f), image_root)
        _INDEX_CACHE[image_root] = idx
    return _INDEX_CACHE[image_root]


def read_csv(path, image_root, file_col="filename", label_col="species"):
    df = pd.read_csv(path)
    for c in (file_col, label_col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not in {path}. Found: {list(df.columns)}")
    if not os.path.isdir(image_root):
        raise FileNotFoundError(f"Image folder '{image_root}' not found (use --image-root)")
    idx = index_images(image_root)
    df = df.rename(columns={label_col: "label"})
    df["path"] = df[file_col].map(idx)
    missing = df["path"].isna().sum()
    if missing:
        print(f"WARNING: {missing}/{len(df)} files in {path} not found under {image_root}; dropping them")
        df = df.dropna(subset=["path"])
    if len(df) == 0:
        raise RuntimeError("No images matched the CSV. Check --image-root.")
    df["label"] = df["label"].astype(str)
    return df[["path", "label"]].reset_index(drop=True)


def build_class_map(df):
    classes = sorted(df["label"].astype(str).unique())
    return {c: i for i, c in enumerate(classes)}


def save_class_map(cmap, path):
    with open(path, "w") as f:
        json.dump(cmap, f, indent=1)


def load_class_map(path):
    with open(path) as f:
        return json.load(f)


class FeatherDataset(Dataset):
    def __init__(self, df, image_root, class_to_idx, transform):
        self.df = df.reset_index(drop=True)
        self.root, self.c2i, self.tf = image_root, class_to_idx, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return self.tf(img), self.c2i[str(r["label"])]


def normalize_relative_path(path):
    return os.path.normcase(os.path.normpath(str(path))).replace("\\", "/")


class FeatureAugmentedFeatherDataset(FeatherDataset):
    """Same image and label as FeatherDataset, plus the handcrafted vector."""

    def __init__(self, df, image_root, class_to_idx, transform, feature_path, feature_rows):
        super().__init__(df, image_root, class_to_idx, transform)
        self.feature_path, self.feature_rows = feature_path, feature_rows
        self._features = None

    def __getitem__(self, i):
        image, label = super().__getitem__(i)
        path = self.df.iloc[i]["path"]
        row = self.feature_rows.get(normalize_relative_path(path))
        if row is None:
            raise KeyError(f"No handcrafted features for '{path}'")
        if self._features is None:
            self._features = np.load(self.feature_path, mmap_mode="r")
        handcrafted = torch.from_numpy(np.array(self._features[row], dtype=np.float32))
        return image, handcrafted, label
