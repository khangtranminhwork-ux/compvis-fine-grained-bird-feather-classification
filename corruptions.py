"""Pixel corruptions shared by augment.py (random strength) and robustness.py (fixed).
Apply them to an image that is ALREADY at the model's input size."""
import io

import numpy as np
from PIL import Image, ImageFilter


def _image(a):
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def gaussian_noise(img, sigma, rng):
    a = np.asarray(img, np.float32)
    return _image(a + rng.normal(0, sigma * 255, a.shape))


def salt_pepper(img, amount, rng):
    a = np.array(img)
    r = rng.random(a.shape[:2])
    a[r < amount / 2] = 0
    a[r > 1 - amount / 2] = 255
    return Image.fromarray(a)


def blur(img, radius, rng=None):
    return img.filter(ImageFilter.GaussianBlur(radius))


def jpeg(img, quality, rng=None):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def downscale(img, factor, rng=None):
    small = img.resize((max(1, int(img.width * factor)), max(1, int(img.height * factor))),
                       Image.BILINEAR)
    return small.resize(img.size, Image.BILINEAR)
