"""Extract feather descriptors into a NumPy matrix and CSV metadata."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from feature_extractor import BirdFeatherFeatureExtractor


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _normalize_key(value):
    key = str(value).strip().replace("\\", "/")
    while key.startswith("./"):
        key = key[2:]
    return key


def _read_labels(csv_path, file_column, label_column):
    if csv_path is None:
        return {}
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or file_column not in reader.fieldnames:
            raise KeyError(f"CSV has no '{file_column}' column")
        if label_column not in reader.fieldnames:
            raise KeyError(f"CSV has no '{label_column}' column")
        labels = {}
        for row in reader:
            key = _normalize_key(row[file_column])
            label = str(row[label_column])
            if key in labels and labels[key] != label:
                raise ValueError(f"Conflicting labels for CSV filename '{key}'")
            labels[key] = label
    return labels


def _label_for(path, relative_path, labels):
    path_key = _normalize_key(relative_path)
    if path_key in labels:
        return labels[path_key]
    name = path.name
    if name in labels:
        return labels[name]
    if labels:
        return ""
    return path.parent.name if path.parent != path else ""


def _image_paths(image_root):
    return sorted(
        path for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def extract_dataset(args, image_paths=None):
    image_root = Path(args.image_root).resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image root '{image_root}' does not exist")
    if image_paths is None:
        paths = _image_paths(image_root)
    else:
        paths = sorted({Path(path).resolve() for path in image_paths})
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Image '{path}' does not exist")
            try:
                path.relative_to(image_root)
            except ValueError as error:
                raise ValueError(
                    f"Image '{path}' is outside image root '{image_root}'"
                ) from error
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported image type: '{path.suffix}'")
    if not paths:
        raise RuntimeError(f"No supported images found under '{image_root}'")

    labels = _read_labels(args.csv, args.file_col, args.label_col)
    use_bcnn = not args.no_bcnn
    extractor = BirdFeatherFeatureExtractor(
        image_size=args.img_size,
        use_bcnn=use_bcnn,
        bcnn_weights=args.bcnn_weights,
        device=args.device,
    )
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_temp = output_dir / "features.tmp.npy"
    metadata_temp = output_dir / "metadata.tmp.csv"
    schema_temp = output_dir / "feature_schema.tmp.json"
    feature_path = output_dir / "features.npy"
    metadata_path = output_dir / "metadata.csv"
    schema_path = output_dir / "feature_schema.json"

    feature_map = None
    schema = None
    try:
        with open(metadata_temp, "w", newline="", encoding="utf-8") as metadata_file:
            writer = csv.DictWriter(metadata_file, fieldnames=("path", "label"))
            writer.writeheader()
            for start in range(0, len(paths), args.batch_size):
                batch_paths = paths[start:start + args.batch_size]
                images = [extractor.prepare(path) for path in batch_paths]
                handcrafted = [
                    extractor.extract_handcrafted(image) for image in images
                ]
                if use_bcnn:
                    deep_features = extractor.extract_bcnn(images)
                    for features, deep in zip(handcrafted, deep_features):
                        features["bcnn"] = deep

                for offset, (path, features) in enumerate(zip(batch_paths, handcrafted)):
                    vector, current_schema = extractor.combine(features)
                    if schema is None:
                        schema = current_schema
                        feature_map = np.lib.format.open_memmap(
                            feature_temp,
                            mode="w+",
                            dtype=np.float32,
                            shape=(len(paths), len(vector)),
                        )
                    elif schema != current_schema or len(vector) != feature_map.shape[1]:
                        raise RuntimeError("Feature dimensions changed during extraction")
                    row_index = start + offset
                    feature_map[row_index] = vector
                    relative_path = path.relative_to(image_root).as_posix()
                    writer.writerow({
                        "path": relative_path,
                        "label": _label_for(path, relative_path, labels),
                    })

        feature_map.flush()
        feature_map = None
        os.replace(feature_temp, feature_path)
        with open(schema_temp, "w", encoding="utf-8") as schema_file:
            json.dump({
                "image_size": args.img_size,
                "normalization": "L2 per block, then weighted concatenation",
                "descriptor": schema,
            }, schema_file, indent=2)
        os.replace(metadata_temp, metadata_path)
        os.replace(schema_temp, schema_path)
    finally:
        if feature_map is not None:
            feature_map.flush()
            del feature_map
        import gc;
        gc.collect()
        for temporary_path in (feature_temp, metadata_temp, schema_temp):
            try:
                if temporary_path.exists():
                    temporary_path.unlink()
            except OSError:
                pass

    print(f"Extracted {len(paths)} images")
    print(f"Features: {feature_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Feature schema: {schema_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", required=True, help="Folder containing feather images")
    parser.add_argument("--out", required=True, help="Output folder for matrix and metadata")
    parser.add_argument("--csv", help="Optional labels CSV, such as a project data split")
    parser.add_argument("--file-col", default="filename")
    parser.add_argument("--label-col", default="species")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--bcnn-weights",
        help="Optional trained checkpoint; otherwise use ImageNet VGG16 weights",
    )
    parser.add_argument(
        "--no-bcnn",
        action="store_true",
        help="Extract only the handcrafted features without loading VGG16",
    )
    args = parser.parse_args()
    if args.img_size < 32:
        parser.error("--img-size must be at least 32")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.no_bcnn and args.bcnn_weights:
        parser.error("--no-bcnn cannot be used with --bcnn-weights")
    if args.device == "auto":
        if args.no_bcnn:
            args.device = "cpu"
        else:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


if __name__ == "__main__":
    extract_dataset(parse_args())
