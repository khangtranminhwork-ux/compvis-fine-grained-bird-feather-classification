"""Optional training augmentation. Only used when train.py gets --augment or --bg-dir."""
import os
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

import corruptions as C
from data import MEAN, STD, Letterbox

GEOMETRY_COLOUR = ["rotate", "brightness", "contrast", "saturation", "hue"]
NOISE = {  # name: (function, weakest, strongest)
    "gaussian": (C.gaussian_noise, 0.01, 0.08),
    "saltpepper": (C.salt_pepper, 0.005, 0.04),
    "blur": (C.blur, 0.3, 1.5),
    "jpeg": (C.jpeg, 30, 90),
    "downscale": (C.downscale, 0.4, 0.9),
}
CHOICES = GEOMETRY_COLOUR + list(NOISE)
EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def border_colour(img):
    a = np.asarray(img)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


class AugmentedFeatherDataset(Dataset):
    def __init__(self, df, image_root, class_to_idx, args):
        self.df = df.reset_index(drop=True)
        self.root, self.c2i = image_root, class_to_idx
        self.ops, self.size = set(args.augment), args.img_size
        self.rotate_deg, self.jitter, self.hue = args.rotate_deg, args.jitter, args.hue
        self.noise_prob, self.bg_prob = args.noise_prob, args.bg_prob
        self.mask_dir, self.backgrounds = args.mask_dir, []

        if args.bg_dir:
            self.backgrounds = sorted(os.path.join(args.bg_dir, f) for f in os.listdir(args.bg_dir)
                                      if f.lower().endswith(EXTENSIONS))
            if not self.backgrounds:
                raise RuntimeError(f"No background images in {args.bg_dir}")
            found = sum(os.path.exists(self._mask_path(p)) for p in self.df["path"])
            if not found:
                raise RuntimeError(f"No masks in {args.mask_dir}. Run: python generate.py masks")
            print(f"{len(self.backgrounds)} backgrounds | masks for {found}/{len(self.df)} images")

        size = args.img_size + args.img_size // 8
        resize = Letterbox(size) if args.padding else T.Resize((size, size))
        # same crop and flip as the original training transform
        self.spatial = T.Compose([resize, T.RandomCrop(args.img_size), T.RandomHorizontalFlip()])
        amount = {k: args.jitter if k in self.ops else 0 for k in ("brightness", "contrast", "saturation")}
        self.colour = T.ColorJitter(hue=args.hue if "hue" in self.ops else 0, **amount)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.df)

    def _mask_path(self, path):
        return os.path.join(self.mask_dir, path + ".png")

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")

        mask = None
        if (self.backgrounds and random.random() < self.bg_prob
                and os.path.exists(self._mask_path(r["path"]))):
            mask = Image.open(self._mask_path(r["path"])).convert("L")

        if "rotate" in self.ops:
            angle = random.uniform(-self.rotate_deg, self.rotate_deg)
            fill = border_colour(img)
            img = img.rotate(angle, Image.BICUBIC, expand=True, fillcolor=fill)
            if mask is not None:
                mask = mask.rotate(angle, Image.BILINEAR, expand=True, fillcolor=0)

        if mask is not None:
            with Image.open(random.choice(self.backgrounds)) as bg:
                bg = ImageOps.fit(bg.convert("RGB"), img.size,
                                  centering=(random.random(), random.random()))
            img = Image.composite(img, bg, mask)

        img = self.colour(self.spatial(img))

        # at most one noise type per image, so they do not pile up
        names = sorted(self.ops & set(NOISE))
        if names and random.random() < self.noise_prob:
            fn, low, high = NOISE[random.choice(names)]
            img = fn(img, random.uniform(low, high), np.random.default_rng(random.getrandbits(32)))

        return self.to_tensor(img), self.c2i[str(r["label"])]
