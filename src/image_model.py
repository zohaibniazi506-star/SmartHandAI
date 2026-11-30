"""Image preprocessing and dataset loading for the ASL image classifier."""

from pathlib import Path
import re

import cv2
import numpy as np


IMAGE_SIZE = (48, 48)
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}

_HOG = cv2.HOGDescriptor(
    _winSize=IMAGE_SIZE,
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def extract_features(image: np.ndarray) -> np.ndarray:
    """Convert an image to a fixed-size HOG vector without distorting its shape."""
    if image is None or image.size == 0:
        raise ValueError("Cannot extract features from an empty image.")

    if image.ndim == 2:
        grayscale = image
    elif image.ndim == 3 and image.shape[2] == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    target_width, target_height = IMAGE_SIZE
    height, width = grayscale.shape
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(
        grayscale,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    border_pixels = np.concatenate(
        (grayscale[0, :], grayscale[-1, :], grayscale[:, 0], grayscale[:, -1])
    )
    background = int(np.median(border_pixels))
    canvas = np.full(
        (target_height, target_width),
        background,
        dtype=np.uint8,
    )
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return _HOG.compute(canvas).reshape(-1).astype(np.float32, copy=False)


def _class_directories(path: Path) -> list[Path]:
    """Return child directories that contain at least one supported image."""
    class_directories = []
    for child in sorted(path.iterdir(), key=lambda item: item.name.lower()):
        if child.is_dir() and any(
            image.is_file()
            and image.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            for image in child.iterdir()
        ):
            class_directories.append(child)
    return class_directories


def resolve_class_root(dataset_path: Path) -> tuple[Path, list[Path]]:
    """Find class folders in common Kaggle archive layouts."""
    dataset_path = Path(dataset_path)
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"ASL dataset folder not found: {dataset_path}. "
            "Extract the Kaggle training images there first."
        )

    frontier = [dataset_path]
    for _ in range(4):
        next_frontier = []
        for directory in frontier:
            class_directories = _class_directories(directory)
            if len(class_directories) >= 2:
                return directory, class_directories

            children = [
                child
                for child in directory.iterdir()
                if child.is_dir()
            ]
            children.sort(
                key=lambda item: (
                    "train" not in item.name.lower(),
                    item.name.lower(),
                )
            )
            next_frontier.extend(children)
        frontier = next_frontier

    raise ValueError(
        f"No class folders with images were found under {dataset_path}. "
        "Expected one folder per label, such as A/, B/, and C/."
    )


def load_dataset_with_groups(
    dataset_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load image features, labels, and participant IDs when filenames provide them."""
    class_root, class_directories = resolve_class_root(dataset_path)
    features = []
    labels = []
    groups = []
    all_samples_have_groups = True
    skipped_images = 0

    for class_directory in class_directories:
        image_paths = sorted(
            (
                path
                for path in class_directory.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda item: str(item).lower(),
        )

        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                skipped_images += 1
                continue

            features.append(extract_features(image))
            labels.append(class_directory.name)
            participant_match = re.match(r"(P\d+)_", image_path.name, re.IGNORECASE)
            if participant_match:
                groups.append(participant_match.group(1).upper())
            else:
                all_samples_have_groups = False
                groups.append("")

    if skipped_images:
        print(f"Skipped unreadable image files: {skipped_images}")

    if not features:
        raise ValueError(f"No readable images found under {class_root}.")

    group_labels = np.asarray(groups, dtype=str) if all_samples_have_groups else None
    return np.stack(features), np.asarray(labels, dtype=str), group_labels


def load_dataset(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load image samples and folder-name labels from a Kaggle-style dataset."""
    features, labels, _ = load_dataset_with_groups(dataset_path)
    return features, labels
