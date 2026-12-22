"""Handcrafted and BCNN feature extraction for single-feather images."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import (
    graycomatrix,
    graycoprops,
    hog,
    local_binary_pattern,
)
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, label, regionprops
from skimage.morphology import binary_closing, disk, remove_small_objects

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

COLOR_BINS = (16, 8, 8)
LBP_POINTS = 8
LBP_RADIUS = 1
GLCM_LEVELS = 16
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
MIXTURE_WEIGHTS = {
    "color": 0.15,
    "texture": 0.20,
    "shape": 0.20,
    "spatial": 0.20,
    "bcnn": 0.25,
}


def prepare_image(image, image_size=224):
    """Convert a path, PIL image, or uint8 RGB array to a padded square RGB array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            pil_image = ImageOps.exif_transpose(opened).convert("RGB")
            return _pad_image(pil_image, image_size)
    if isinstance(image, Image.Image):
        pil_image = ImageOps.exif_transpose(image).convert("RGB")
        return _pad_image(pil_image, image_size)

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3)")
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating) and array.size and array.max() <= 1:
            array = np.clip(array * 255, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
    return _pad_image(Image.fromarray(array), image_size)


def _pad_image(image, image_size):
    resampling = getattr(Image, "Resampling", Image)
    padded = ImageOps.pad(
        image,
        (image_size, image_size),
        method=resampling.LANCZOS,
        color=(255, 255, 255),
        centering=(0.5, 0.5),
    )
    return np.asarray(padded, dtype=np.uint8)


def _channel_histogram(values, bins):
    histogram, _ = np.histogram(values, bins=bins, range=(0, 1))
    histogram = histogram.astype(np.float32)
    return histogram / max(float(histogram.sum()), 1.0)


def _color_histogram(hsv):
    return np.concatenate((
        _channel_histogram(hsv[:, :, 0], COLOR_BINS[0]),
        _channel_histogram(hsv[:, :, 1], COLOR_BINS[1]),
        _channel_histogram(hsv[:, :, 2], COLOR_BINS[2]),
    ))


def _lbp_map(gray):
    gray_u8 = np.round(np.clip(gray, 0, 1) * 255).astype(np.uint8)
    return local_binary_pattern(
        gray_u8, LBP_POINTS, LBP_RADIUS, method="uniform"
    ).astype(np.float32)


def _lbp_histogram(lbp):
    bins = np.arange(0, LBP_POINTS + 3)
    histogram, _ = np.histogram(lbp, bins=bins)
    histogram = histogram.astype(np.float32)
    return histogram / max(float(histogram.sum()), 1.0)


def _glcm_features(gray):
    quantized = np.minimum(
        (np.clip(gray, 0, 1) * 255).astype(np.uint16) * GLCM_LEVELS // 256,
        GLCM_LEVELS - 1,
    ).astype(np.uint8)
    matrix = graycomatrix(
        quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    feature_values = []
    normalizers = {
        "contrast": (GLCM_LEVELS - 1) ** 2,
        "dissimilarity": GLCM_LEVELS - 1,
        "homogeneity": 1.0,
        "energy": 1.0,
        "correlation": None,
        "ASM": 1.0,
    }
    for name, normalizer in normalizers.items():
        values = graycoprops(matrix, name).mean(axis=1)
        if name == "correlation":
            values = (values + 1) / 2
        else:
            values = values / normalizer
        feature_values.extend(values.tolist())
    return np.asarray(feature_values, dtype=np.float32)


def _spatial_features(hsv, lbp):
    height, width = hsv.shape[:2]
    features = []
    for grid_size in (1, 2, 4):
        for row in range(grid_size):
            y0, y1 = row * height // grid_size, (row + 1) * height // grid_size
            for column in range(grid_size):
                x0, x1 = column * width // grid_size, (column + 1) * width // grid_size
                features.append(_color_histogram(hsv[y0:y1, x0:x1]))
                features.append(_lbp_histogram(lbp[y0:y1, x0:x1]))
    return np.concatenate(features)


def _foreground_mask(rgb, gray):
    rgb_float = rgb.astype(np.float32) / 255
    border = np.concatenate((
        rgb_float[0], rgb_float[-1], rgb_float[:, 0], rgb_float[:, -1]
    ))
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=1)
    distance = np.linalg.norm(rgb_float - background, axis=2)
    threshold = max(0.08, float(np.percentile(border_distance, 95)) + 0.03)
    mask = distance > threshold

    foreground_fraction = float(mask.mean())
    if not 0.001 < foreground_fraction < 0.9:
        threshold = threshold_otsu(gray)
        candidates = (gray < threshold, gray > threshold)
        valid = [
            candidate for candidate in candidates
            if 0.001 < float(candidate.mean()) < 0.9
        ]
        if valid:
            mask = min(
                valid,
                key=lambda candidate: float(candidate[0].mean())
                + float(candidate[-1].mean())
                + float(candidate[:, 0].mean())
                + float(candidate[:, -1].mean()),
            )

    mask = binary_closing(mask, footprint=disk(3))
    mask = remove_small_objects(mask, min_size=max(8, int(mask.size * 0.0005)))
    components = label(mask)
    if components.max() == 0:
        return np.zeros(mask.shape, dtype=bool)

    counts = np.bincount(components.ravel())
    counts[0] = 0
    mask = components == int(np.argmax(counts))
    return binary_fill_holes(mask)


def _shape_features(rgb, gray):
    mask = _foreground_mask(rgb, gray)
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    regions = regionprops(mask.astype(np.uint8))
    geometry = np.zeros(11, dtype=np.float32)
    radial = np.zeros(32, dtype=np.float32)
    fourier = np.zeros(16, dtype=np.float32)
    if regions:
        region = regions[0]
        height, width = mask.shape
        min_row, min_col, max_row, max_col = region.bbox
        box_height = max(max_row - min_row, 1)
        box_width = max(max_col - min_col, 1)
        perimeter = float(region.perimeter)
        compactness = (
            4 * math.pi * region.area / (perimeter * perimeter)
            if perimeter > 0 else 0.0
        )
        geometry = np.asarray((
            region.area / mask.size,
            perimeter / (2 * (height + width)),
            math.log(box_width / box_height),
            region.eccentricity,
            region.solidity,
            region.extent,
            compactness,
            region.centroid[1] / max(width - 1, 1),
            region.centroid[0] / max(height - 1, 1),
            math.sin(2 * region.orientation),
            math.cos(2 * region.orientation),
        ), dtype=np.float32)

        contours = find_contours(mask.astype(np.float32), 0.5)
        if contours:
            contour = max(contours, key=len)
            samples = np.linspace(0, len(contour) - 1, 32).astype(np.intp)
            points = contour[samples]
            center = np.asarray(region.centroid)
            radial = np.linalg.norm(points - center, axis=1).astype(np.float32)
            radial /= max(float(radial.max()), 1e-6)
            spectrum = np.abs(np.fft.rfft(radial))
            fourier = (spectrum[1:17] / max(float(spectrum[1]), 1e-6)).astype(np.float32)

    return np.concatenate((hog_features, geometry, radial, fourier))


def extract_handcrafted_features(rgb_image):
    """Return HSV, LBP+GLCM, HOG+contour, and spatial descriptors."""
    rgb = np.asarray(rgb_image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a preprocessed uint8 RGB image")
    gray = rgb2gray(rgb)
    hsv = rgb2hsv(rgb)
    lbp = _lbp_map(gray)
    return {
        "color": _color_histogram(hsv),
        "texture": np.concatenate((_lbp_histogram(lbp), _glcm_features(gray))),
        "shape": _shape_features(rgb, gray),
        "spatial": _spatial_features(hsv, lbp),
    }


class BirdFeatherFeatureExtractor:
    """Build normalized handcrafted and optional symmetric-BCNN descriptors."""

    def __init__(
        self,
        image_size=224,
        use_bcnn=True,
        bcnn_weights=None,
        device="cpu",
    ):
        if image_size < 32:
            raise ValueError("image_size must be at least 32")
        self.image_size = image_size
        self.device = device
        self.bcnn_model = None
        self._torch = None
        if use_bcnn:
            self._load_bcnn(bcnn_weights)

    def _load_bcnn(self, weights_path):
        import torch

        from models.bcnn import BCNN

        self._torch = torch
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        if weights_path:
            checkpoint = torch.load(
                weights_path, map_location="cpu", weights_only=True
            )
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            if not isinstance(checkpoint, dict):
                raise TypeError("BCNN checkpoint must contain a state dictionary")
            state = {
                key.removeprefix("module."): value
                for key, value in checkpoint.items()
            }
            classifier_weight = state.get("fc.weight")
            if classifier_weight is None or classifier_weight.ndim != 2:
                raise ValueError("BCNN checkpoint is missing a valid 'fc.weight'")
            model = BCNN(
                num_classes=classifier_weight.shape[0], pretrained=False
            )
            model.load_state_dict(state)
        else:
            model = BCNN(num_classes=1, pretrained=True)

        self.bcnn_model = model.to(self.device).eval()

    def prepare(self, image):
        return prepare_image(image, self.image_size)

    def extract_handcrafted(self, rgb_image):
        return extract_handcrafted_features(rgb_image)

    def extract_bcnn(self, rgb_images):
        if self.bcnn_model is None:
            raise RuntimeError("BCNN extraction was not enabled")
        torch = self._torch
        batch = np.stack(rgb_images).astype(np.float32) / 255
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)
        mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = tensor.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        with torch.inference_mode():
            bilinear = self.bcnn_model.extract_features(tensor)
            channels = math.isqrt(bilinear.shape[1])
            if channels * channels != bilinear.shape[1]:
                raise ValueError("BCNN descriptor is not a square bilinear vector")
            matrix = bilinear.reshape(-1, channels, channels)
            indices = torch.triu_indices(channels, channels, device=tensor.device)
            compact = matrix[:, indices[0], indices[1]]
            scale = torch.where(
                indices[0] == indices[1],
                torch.ones_like(indices[0], dtype=compact.dtype),
                torch.full_like(indices[0], math.sqrt(2), dtype=compact.dtype),
            )
            return (compact * scale).cpu().numpy().astype(np.float32)

    def combine(self, groups):
        unknown = set(groups) - set(MIXTURE_WEIGHTS)
        if unknown:
            raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
        if not groups:
            raise ValueError("At least one feature group is required")
        weights = {
            name: weight
            for name, weight in MIXTURE_WEIGHTS.items()
            if name in groups
        }
        weight_sum = sum(weights.values())
        normalized = []
        schema = {}
        offset = 0
        for name, weight in weights.items():
            vector = np.asarray(groups[name], dtype=np.float32).reshape(-1)
            if not np.isfinite(vector).all():
                raise ValueError(f"Feature group '{name}' contains non-finite values")
            norm = float(np.linalg.norm(vector))
            block = vector / max(norm, 1e-12)
            block *= weight / weight_sum
            normalized.append(block)
            schema[name] = {
                "start": offset,
                "stop": offset + len(block),
                "weight": weight / weight_sum,
            }
            offset += len(block)
        return np.concatenate(normalized), schema
