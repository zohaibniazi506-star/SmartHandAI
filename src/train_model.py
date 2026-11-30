"""Train the ASL image classifier from class-foldered image data."""

import math
import os
from collections import Counter

import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import train_test_split

if __package__:
    from .image_model import load_dataset_with_groups
else:
    from image_model import load_dataset_with_groups


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "asl_alphabet_train")
MODEL_PATH = os.path.join(BASE_DIR, "models", "asl_alphabet_model.pkl")


def train_model(dataset_path=DATASET_PATH, model_path=MODEL_PATH):
    features, labels, groups = load_dataset_with_groups(dataset_path)
    class_counts = Counter(labels)
    classes = sorted(class_counts)

    if len(classes) < 2:
        raise ValueError("The training dataset must contain at least two classes.")

    too_small = {
        label: count for label, count in class_counts.items() if count < 2
    }
    if too_small:
        details = ", ".join(
            f"{label} ({count})" for label, count in sorted(too_small.items())
        )
        raise ValueError(
            "Each class needs at least two readable images for a stratified split. "
            f"Too few: {details}"
        )

    test_count = max(len(classes), math.ceil(len(labels) * 0.2))
    if len(labels) - test_count < len(classes):
        raise ValueError(
            "Not enough images to put at least one sample from every class "
            "in both training and test sets."
        )

    if groups is not None and len(set(groups)) > 1:
        splitter = GroupShuffleSplit(
            n_splits=100,
            test_size=0.2,
            random_state=42,
        )
        split = next(
            (
                (train_indices, test_indices)
                for train_indices, test_indices in splitter.split(
                    features,
                    labels,
                    groups,
                )
                if set(labels[train_indices]) == set(classes)
                and set(labels[test_indices]) == set(classes)
            ),
            None,
        )
        if split is None:
            raise ValueError(
                "Could not make a participant-separated validation split with "
                "every class represented in both sets. Check dataset labels "
                "and participant coverage."
            )
        train_indices, test_indices = split
        x_train, x_test = features[train_indices], features[test_indices]
        y_train, y_test = labels[train_indices], labels[test_indices]
        validation_method = "participant-separated"
    else:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=test_count,
            random_state=42,
            stratify=labels,
        )
        validation_method = "stratified random"

    model = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    model.fit(features, labels)
    model_directory = os.path.dirname(os.fspath(model_path))
    if model_directory:
        os.makedirs(model_directory, exist_ok=True)
    joblib.dump(model, model_path)

    print(f"Classes: {len(classes)}")
    print(f"Validation: {validation_method}")
    print(f"Validation training images: {len(x_train)}")
    print(f"Test images: {len(x_test)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        classification_report(
            y_test,
            predictions,
            labels=classes,
            zero_division=0,
        )
    )
    print(f"Final model images: {len(labels)}")
    print(f"Saved model: {model_path}")
    return accuracy


if __name__ == "__main__":
    train_model()
