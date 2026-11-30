"""Train and evaluate a pretrained YOLO ASL image classifier."""

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score

if __package__:
    from .image_model import SUPPORTED_IMAGE_EXTENSIONS, extract_features
else:
    from image_model import SUPPORTED_IMAGE_EXTENSIONS, extract_features


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "asl_hg_yolo_dataset"
DEFAULT_PROJECT_PATH = BASE_DIR / "runs" / "classify"
DEFAULT_PRETRAINED_WEIGHTS = "yolo11n-cls.pt"
DEFAULT_EPOCHS = 10
DEFAULT_IMAGE_SIZE = 160
DEFAULT_BATCH_SIZE = 16
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "val"
TEST_SPLIT = "test"


def _class_directories(dataset_path: Path, split: str) -> list[Path]:
    split_path = dataset_path / split
    if not split_path.is_dir():
        raise FileNotFoundError(f"Dataset split not found: {split_path}")
    class_directories = sorted(
        (path for path in split_path.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    if len(class_directories) != 36:
        raise ValueError(
            f"Expected 36 class folders in {split_path}, "
            f"found {len(class_directories)}."
        )
    return class_directories


def _image_paths(class_directory: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in class_directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path).lower(),
    )


def load_hog_split(
    dataset_path: Path,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load HOG features for one prepared dataset split."""
    features = []
    labels = []
    for class_directory in _class_directories(dataset_path, split):
        image_paths = _image_paths(class_directory)
        if not image_paths:
            raise ValueError(
                f"No supported images found in {class_directory}."
            )
        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Could not read dataset image: {image_path}")
            features.append(extract_features(image))
            labels.append(class_directory.name)
    if not features:
        raise ValueError(f"No images found in dataset split {split!r}.")
    return np.stack(features), np.asarray(labels, dtype=str)


def _summarize_predictions(
    actual_labels: list[str],
    predicted_labels: list[str],
    top5_labels: list[list[str]],
    classes: list[str],
) -> dict:
    """Return top-1, top-5, and per-class accuracy for a prediction batch."""
    if not (
        len(actual_labels) == len(predicted_labels) == len(top5_labels)
    ):
        raise ValueError("Actual, predicted, and top-5 result lengths differ.")
    if not actual_labels:
        raise ValueError("Cannot evaluate an empty test set.")

    total_by_class = Counter(actual_labels)
    correct_by_class = Counter(
        actual
        for actual, predicted in zip(actual_labels, predicted_labels)
        if actual == predicted
    )
    top5_correct = sum(
        actual in candidates
        for actual, candidates in zip(actual_labels, top5_labels)
    )
    return {
        "samples": len(actual_labels),
        "top1_accuracy": accuracy_score(actual_labels, predicted_labels),
        "top5_accuracy": top5_correct / len(actual_labels),
        "per_class_top1_accuracy": {
            label: {
                "correct": correct_by_class[label],
                "total": total_by_class[label],
                "accuracy": (
                    correct_by_class[label] / total_by_class[label]
                    if total_by_class[label]
                    else None
                ),
            }
            for label in classes
        },
    }


def evaluate_yolo_test_set(
    model,
    dataset_path: Path,
    image_size: int,
    batch_size: int,
    device: str,
) -> dict:
    """Evaluate the held-out test split once and collect per-class accuracy."""
    test_path = dataset_path / TEST_SPLIT
    class_directories = _class_directories(dataset_path, TEST_SPLIT)
    classes = [path.name for path in class_directories]
    test_image_paths = [
        image_path
        for class_directory in class_directories
        for image_path in _image_paths(class_directory)
    ]
    if not test_image_paths:
        raise ValueError(f"No supported images found in test split: {test_path}")
    actual_labels = []
    predicted_labels = []
    top5_labels = []

    predictions = model.predict(
        source=[str(image_path) for image_path in test_image_paths],
        stream=True,
        imgsz=image_size,
        batch=batch_size,
        workers=0,
        device=device,
        verbose=False,
    )
    for result in predictions:
        if result.probs is None:
            raise RuntimeError(
                f"YOLO returned no classification probabilities for {result.path}."
            )
        image_path = Path(result.path)
        actual_label = image_path.parent.name
        if actual_label not in classes:
            raise ValueError(
                f"Image is outside the expected test classes: {result.path}"
            )
        probabilities = result.probs.data
        top_indices = probabilities.topk(min(5, len(classes))).indices.tolist()
        names = result.names
        actual_labels.append(actual_label)
        predicted_labels.append(names[int(probabilities.argmax().item())])
        top5_labels.append([names[int(index)] for index in top_indices])

    expected_count = len(test_image_paths)
    if len(actual_labels) != expected_count:
        raise RuntimeError(
            f"YOLO predicted {len(actual_labels)} test images, "
            f"but {expected_count} images were found."
        )
    report = _summarize_predictions(
        actual_labels,
        predicted_labels,
        top5_labels,
        classes,
    )
    report["participant_split"] = "P9-P10"
    report["test_directory"] = str(test_path.resolve())
    return report


def evaluate_hog_baseline(
    dataset_path: Path,
    output_path: Path,
) -> dict:
    """Train the prior HOG/ExtraTrees approach on the same clean split."""
    train_features, train_labels = load_hog_split(dataset_path, TRAIN_SPLIT)
    test_features, test_labels = load_hog_split(dataset_path, TEST_SPLIT)
    classes = [path.name for path in _class_directories(dataset_path, TRAIN_SPLIT)]

    model = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    class_probabilities = model.predict_proba(test_features)
    top_indices = np.argsort(class_probabilities, axis=1)[:, -5:]
    report = _summarize_predictions(
        test_labels.tolist(),
        predictions.tolist(),
        [
            [str(model.classes_[index]) for index in row[::-1]]
            for row in top_indices
        ],
        classes,
    )
    report["model"] = "HOG + ExtraTrees"
    report["train_samples"] = len(train_labels)
    report["train_participants"] = "P1-P7"
    report["test_participants"] = "P9-P10"
    joblib.dump(model, output_path)
    return report


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    project_path: Path = DEFAULT_PROJECT_PATH,
    pretrained_weights: str = DEFAULT_PRETRAINED_WEIGHTS,
    epochs: int = DEFAULT_EPOCHS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
) -> Path:
    """Train YOLO using train/val only, then evaluate held-out test signers."""
    dataset_path = Path(dataset_path).resolve()
    project_path = Path(project_path).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Prepared YOLO dataset not found: {dataset_path}")
    if epochs < 1 or image_size < 32 or batch_size < 1:
        raise ValueError("Epochs, image size, and batch size must be positive.")
    train_classes = [
        path.name for path in _class_directories(dataset_path, TRAIN_SPLIT)
    ]
    validation_classes = [
        path.name for path in _class_directories(dataset_path, VALIDATION_SPLIT)
    ]
    test_classes = [
        path.name for path in _class_directories(dataset_path, TEST_SPLIT)
    ]
    if not train_classes == validation_classes == test_classes:
        raise ValueError("Train, validation, and test classes do not match.")

    from ultralytics import YOLO

    run_name = f"asl_hg_yolo11n_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_path = project_path / run_name
    if run_path.exists():
        raise FileExistsError(
            f"Training output already exists: {run_path}. "
            "Choose a new project path or run again later."
        )
    run_path.mkdir(parents=True)

    config = {
        "model": pretrained_weights,
        "dataset": str(dataset_path),
        "train_participants": "P1-P7",
        "validation_participants": "P8",
        "test_participants": "P9-P10",
        "epochs": epochs,
        "image_size": image_size,
        "batch_size": batch_size,
        "device": device,
        "workers": 0,
        "test_evaluated_after_training": True,
    }
    (run_path / "training_config.json").write_text(
        json.dumps(config, indent=2) + os.linesep,
        encoding="utf-8",
    )

    try:
        hog_report = evaluate_hog_baseline(
            dataset_path,
            run_path / "hog_extratrees_baseline.pkl",
        )
        (run_path / "hog_baseline_metrics.json").write_text(
            json.dumps(hog_report, indent=2) + os.linesep,
            encoding="utf-8",
        )
        print(
            "Same-split HOG + ExtraTrees top-1 accuracy: "
            f"{hog_report['top1_accuracy'] * 100:.2f}%"
        )

        model = YOLO(pretrained_weights)
        model.train(
            data=str(dataset_path),
            epochs=epochs,
            imgsz=image_size,
            batch=batch_size,
            device=device,
            workers=0,
            patience=max(3, epochs // 2),
            seed=42,
            deterministic=True,
            cache=False,
            project=str(project_path),
            name=run_name,
            exist_ok=True,
            plots=True,
        )

        best_weights = run_path / "weights" / "best.pt"
        if not best_weights.is_file():
            raise FileNotFoundError(
                f"Training did not produce the expected checkpoint: {best_weights}"
            )

        best_model = YOLO(str(best_weights))
        yolo_report = evaluate_yolo_test_set(
            best_model,
            dataset_path,
            image_size,
            batch_size,
            device,
        )
        yolo_report["model"] = "YOLO11n-cls pretrained"
        yolo_report["train_samples"] = sum(
            len(_image_paths(class_directory))
            for class_directory in _class_directories(dataset_path, TRAIN_SPLIT)
        )
        yolo_report["validation_participants"] = "P8"
        (run_path / "yolo_test_metrics.json").write_text(
            json.dumps(yolo_report, indent=2) + os.linesep,
            encoding="utf-8",
        )

        comparison = {
            "evaluation_split": "P9-P10",
            "hog_extratrees": hog_report,
            "yolo11n_classification": yolo_report,
            "test_set_used_for_model_selection": False,
        }
        (run_path / "comparison_metrics.json").write_text(
            json.dumps(comparison, indent=2) + os.linesep,
            encoding="utf-8",
        )
        print(f"YOLO test top-1 accuracy: {yolo_report['top1_accuracy'] * 100:.2f}%")
        print(f"YOLO test top-5 accuracy: {yolo_report['top5_accuracy'] * 100:.2f}%")
        print(
            "HOG/ExtraTrees test top-1 accuracy: "
            f"{hog_report['top1_accuracy'] * 100:.2f}%"
        )
        print(f"Per-class and comparison metrics saved under: {run_path}")
    except Exception as error:
        (run_path / "training_error.txt").write_text(
            f"{type(error).__name__}: {error}{os.linesep}",
            encoding="utf-8",
        )
        raise

    return run_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a pretrained YOLO classifier on the prepared ASL-HG "
            "dataset and evaluate held-out test participants."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT_PATH)
    parser.add_argument("--weights", default=DEFAULT_PRETRAINED_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    run_path = train_and_evaluate(
        dataset_path=arguments.dataset,
        project_path=arguments.project,
        pretrained_weights=arguments.weights,
        epochs=arguments.epochs,
        image_size=arguments.imgsz,
        batch_size=arguments.batch,
        device=arguments.device,
    )
    print(f"Training and evaluation complete: {run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
