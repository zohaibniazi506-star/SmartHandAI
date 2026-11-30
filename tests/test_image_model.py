from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import cv2
import joblib
import numpy as np

from src.image_model import (
    extract_features,
    load_dataset,
    load_dataset_with_groups,
    resolve_class_root,
)
from src.main import (
    crop_hand,
    load_classifier,
    predict_probabilities,
    PredictionStabilizer,
)
from src.fingerspelling import FingerspellingBuffer, MotionLetterRecognizer
from src.ui import action_at, render_dashboard
from src.prepare_yolo_dataset import prepare_yolo_dataset
from src.train_yolo_classifier import (
    _summarize_predictions,
    evaluate_yolo_test_set,
)
from src.train_model import train_model


class ImageModelTests(unittest.TestCase):
    def _write_sample(self, path: Path, label: str, index: int) -> None:
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        if label == "A":
            x = 25 + index
            cv2.line(image, (x, 10), (x, 86), (255, 255, 255), 8)
        else:
            y = 25 + index
            cv2.line(image, (10, y), (86, y), (255, 255, 255), 8)
        self.assertTrue(cv2.imwrite(str(path), image))

    def test_feature_extraction_returns_finite_fixed_length_vector(self):
        features = extract_features(np.zeros((40, 60, 3), dtype=np.uint8))

        self.assertEqual(features.shape, (900,))
        self.assertTrue(np.isfinite(features).all())

    def test_hand_crop_is_inside_frame_and_nonempty(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        landmarks = [
            SimpleNamespace(x=0.25, y=0.2),
            SimpleNamespace(x=0.75, y=0.8),
        ]

        cropped = crop_hand(frame, landmarks)

        self.assertIsNotNone(cropped)
        image, (x0, y0, x1, y1) = cropped
        self.assertGreater(image.size, 0)
        self.assertGreaterEqual(x0, 0)
        self.assertGreaterEqual(y0, 0)
        self.assertLessEqual(x1, frame.shape[1])
        self.assertLessEqual(y1, frame.shape[0])

    def test_yolo_classifier_loads_checkpoint_class_order(self):
        labels = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set("0123456789"))

        class FakeModel:
            names = dict(enumerate(labels))

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "best.pt"
            checkpoint.touch()
            with (
                patch("src.main.YOLO_MODEL_PATH", str(checkpoint)),
                patch("ultralytics.YOLO", return_value=FakeModel()),
            ):
                model, classes = load_classifier("yolo")

        self.assertEqual(classes, labels)
        self.assertIsInstance(model, FakeModel)

    def test_yolo_prediction_returns_probabilities_for_one_hand(self):
        expected = np.full(36, 1 / 36, dtype=np.float32)

        class FakeTensor:
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return expected

        class FakeModel:
            def predict(self, **kwargs):
                self.options = kwargs
                return [SimpleNamespace(probs=SimpleNamespace(data=FakeTensor()))]

        model = FakeModel()
        hand_image = np.zeros((96, 96, 3), dtype=np.uint8)
        probabilities = predict_probabilities(model, "yolo", hand_image)

        self.assertEqual(probabilities.shape, (36,))
        self.assertTrue(np.allclose(probabilities, expected))
        self.assertEqual(model.options["device"], "cpu")
        self.assertEqual(model.options["source"], [hand_image])

    def test_prediction_stabilizer_ignores_single_frame_class_spike(self):
        stabilizer = PredictionStabilizer(["A", "B"])

        self.assertEqual(
            stabilizer.update(np.array([0.95, 0.05]))[0],
            "Uncertain - hold steady",
        )
        self.assertEqual(stabilizer.update(np.array([0.95, 0.05]))[0], "A")
        self.assertEqual(stabilizer.update(np.array([0.05, 0.95]))[0], "A")
        self.assertEqual(stabilizer.update(np.array([0.95, 0.05]))[0], "A")
        self.assertEqual(stabilizer.current_index, 0)

    def test_prediction_stabilizer_smooths_displayed_confidence(self):
        stabilizer = PredictionStabilizer(["A", "B"])
        stabilizer.update(np.array([0.95, 0.05]))
        stabilizer.update(np.array([0.95, 0.05]))
        _, initial_confidence = stabilizer.update(np.array([0.95, 0.05]))

        _, changed_confidence = stabilizer.update(np.array([0.70, 0.30]))

        self.assertLess(changed_confidence, initial_confidence)
        self.assertGreater(changed_confidence, 0.70)

    def test_prediction_stabilizer_changes_label_after_brief_agreement(self):
        stabilizer = PredictionStabilizer(["A", "B"])

        stabilizer.update(np.array([0.95, 0.05]))
        stabilizer.update(np.array([0.95, 0.05]))
        self.assertEqual(stabilizer.update(np.array([0.05, 0.95]))[0], "A")
        label, confidence = stabilizer.update(np.array([0.05, 0.95]))
        self.assertEqual(label, "A")
        label, confidence = stabilizer.update(np.array([0.05, 0.95]))

        self.assertEqual(label, "B")
        self.assertGreaterEqual(confidence, 0.70)

    def test_prediction_stabilizer_resets_when_hand_is_lost(self):
        stabilizer = PredictionStabilizer(["A", "B"])
        stabilizer.update(np.array([0.95, 0.05]))
        stabilizer.update(np.array([0.95, 0.05]))

        stabilizer.reset()

        self.assertEqual(stabilizer.update(np.array([0.95, 0.05]))[0],
                         "Uncertain - hold steady")
        self.assertIsNone(stabilizer.current_index)

    def test_prediction_stabilizer_clears_stale_label_after_low_confidence(self):
        stabilizer = PredictionStabilizer(["A", "B"])
        stabilizer.update(np.array([0.95, 0.05]))
        self.assertEqual(stabilizer.update(np.array([0.95, 0.05]))[0], "A")

        self.assertEqual(stabilizer.update(np.array([0.50, 0.50]))[0], "A")
        label, _ = stabilizer.update(np.array([0.50, 0.50]))

        self.assertEqual(label, "Uncertain - hold steady")

    def test_fingerspelling_buffer_commits_stable_letter_once(self):
        buffer = FingerspellingBuffer()

        self.assertEqual(buffer.update("A", 0.9, True, 0.0), "A")
        self.assertIsNone(buffer.update("A", 0.95, True, 0.2))
        self.assertEqual(buffer.update("B", 0.9, True, 0.4), "B")
        self.assertEqual(buffer.text, "AB")

    def test_fingerspelling_buffer_requires_release_before_repeating(self):
        buffer = FingerspellingBuffer()
        buffer.update("A", 0.9, True, 0.0)
        self.assertIsNone(buffer.update("A", 0.95, True, 0.2))

        buffer.update("No hand", 0.0, False, 0.3)
        buffer.update("No hand", 0.0, False, 0.9)

        self.assertEqual(buffer.update("A", 0.9, True, 1.0), "A")
        self.assertEqual(buffer.text, "AA")

    def test_fingerspelling_buffer_requires_motion_for_j_and_z(self):
        buffer = FingerspellingBuffer()

        self.assertIsNone(buffer.update("J", 0.99, True, 0.0))
        self.assertIsNone(buffer.update("Z", 0.99, True, 0.1))
        self.assertEqual(buffer.commit_motion_letter("J"), "J")
        self.assertEqual(buffer.text, "J")

    def test_fingerspelling_buffer_edit_controls(self):
        buffer = FingerspellingBuffer()
        buffer.commit("A")
        buffer.add_space()
        buffer.commit("B")
        buffer.backspace()
        self.assertEqual(buffer.text, "A ")

        buffer.clear()
        self.assertEqual(buffer.text, "")
        self.assertIsNone(buffer.last_committed_label)

    def test_dashboard_renders_live_preview_and_interactive_controls(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        dashboard, buttons = render_dashboard(
            frame,
            "A",
            85.0,
            "CAT",
            24.0,
        )

        self.assertEqual(dashboard.shape, (604, 1002, 3))
        self.assertEqual(
            set(buttons),
            {"space", "undo", "clear", "exit"},
        )
        for action, bounds in buttons.items():
            x0, y0, x1, y1 = bounds
            self.assertEqual(
                action_at(buttons, (x0 + x1) // 2, (y0 + y1) // 2),
                action,
            )
        self.assertEqual(action_at(buttons, 0, 0), None)

    def test_motion_letter_templates_match_j_and_z_paths(self):
        j_path = [
            (0.75, 0.0),
            (0.75, 0.3),
            (0.75, 0.65),
            (0.6, 0.88),
            (0.25, 0.9),
        ]
        z_path = [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
        ]

        self.assertTrue(MotionLetterRecognizer._matches_template(j_path, "J"))
        self.assertTrue(MotionLetterRecognizer._matches_template(z_path, "Z"))
        self.assertFalse(MotionLetterRecognizer._matches_template(j_path, "Z"))
        self.assertFalse(MotionLetterRecognizer._matches_template(z_path, "J"))

    def test_motion_recognizer_can_check_a_buffered_trace(self):
        recognizer = MotionLetterRecognizer()
        for index in range(8):
            recognizer.index_history.append(
                (index * 0.1, float(index % 2), float(index % 3))
            )

        self.assertFalse(recognizer._find_trace(recognizer.index_history, "Z", 0.7))

    def test_motion_recognizer_discards_path_when_required_posture_is_lost(self):
        landmarks = [SimpleNamespace(x=0.5, y=0.7) for _ in range(21)]
        landmarks[0].y = 0.9
        landmarks[5].x = 0.45
        landmarks[17].x = 0.55
        landmarks[6].y = 0.55
        landmarks[8].y = 0.35
        landmarks[18].y = 0.55
        landmarks[20].y = 0.7
        recognizer = MotionLetterRecognizer()

        recognizer.update(landmarks, (480, 640, 3), 0.0)
        self.assertEqual(len(recognizer.index_history), 1)

        landmarks[8].y = 0.7
        landmarks[20].y = 0.35
        recognizer.update(landmarks, (480, 640, 3), 0.1)

        self.assertEqual(len(recognizer.index_history), 0)
        self.assertEqual(len(recognizer.pinky_history), 1)

    def test_hog_prediction_uses_existing_feature_extractor(self):
        class FakeModel:
            def predict_proba(self, features):
                self.features = features
                return np.array([[0.25, 0.75]])

        model = FakeModel()
        hand_image = np.zeros((96, 96, 3), dtype=np.uint8)

        probabilities = predict_probabilities(model, "hog", hand_image)

        self.assertEqual(probabilities.shape, (2,))
        self.assertAlmostEqual(float(probabilities[1]), 0.75)
        self.assertEqual(model.features.shape, (1, 900))

    def test_load_dataset_finds_nested_kaggle_class_folders(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory) / "asl_alphabet_train"
            class_root = dataset / "asl_alphabet_train"
            for label in ("A", "B"):
                class_directory = class_root / label
                class_directory.mkdir(parents=True)
                for index in range(2):
                    self._write_sample(
                        class_directory / f"{index}.jpg",
                        label,
                        index,
                    )

            resolved_root, classes = resolve_class_root(dataset)
            features, labels = load_dataset(dataset)

            self.assertEqual(resolved_root, class_root)
            self.assertEqual([directory.name for directory in classes], ["A", "B"])
            self.assertEqual(features.shape, (4, 900))
            self.assertEqual(set(labels), {"A", "B"})

    def test_load_dataset_extracts_participant_groups_from_filenames(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory) / "dataset"
            for label in ("A", "B"):
                class_directory = dataset / label
                class_directory.mkdir(parents=True)
                for participant in ("P1", "P2"):
                    self._write_sample(
                        class_directory / f"{participant}_sample.jpg",
                        label,
                        0,
                    )

            _, labels, groups = load_dataset_with_groups(dataset)

            self.assertEqual(set(labels), {"A", "B"})
            self.assertIsNotNone(groups)
            self.assertEqual(set(groups), {"P1", "P2"})

    def test_training_uses_participant_split_and_saves_predictor(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory) / "dataset"
            for label in ("A", "B"):
                class_directory = dataset / label
                class_directory.mkdir(parents=True)
                for index in range(6):
                    participant = index % 3 + 1
                    self._write_sample(
                        class_directory / f"P{participant}_{index}.png",
                        label,
                        index,
                    )

            model_path = Path(temporary_directory) / "models" / "asl.pkl"
            output = StringIO()
            with redirect_stdout(output):
                train_model(dataset, model_path)

            self.assertIn("Validation: participant-separated", output.getvalue())
            model = joblib.load(model_path)
            sample = extract_features(
                cv2.imread(str(dataset / "A" / "P1_0.png"))
            ).reshape(1, -1)
            self.assertIn(model.predict(sample)[0], {"A", "B"})
            self.assertEqual(model.predict_proba(sample).shape, (1, 2))

    def test_prepare_yolo_dataset_deduplicates_and_separates_signers(self):
        labels = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set("0123456789"))
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            inner_buffer = temporary_path / "processed.zip"
            archive_path = temporary_path / "ASL-HG.zip"
            output_path = temporary_path / "yolo_dataset"

            with zipfile.ZipFile(inner_buffer, "w") as processed_archive:
                duplicate_bytes = None
                for label in labels:
                    for participant in (1, 8, 9):
                        image = np.random.default_rng(
                            labels.index(label) * 100 + participant
                        ).integers(0, 256, (48, 48, 3), dtype=np.uint8)
                        success, encoded = cv2.imencode(".jpg", image)
                        self.assertTrue(success)
                        encoded_image = encoded.tobytes()
                        if label == "A" and participant == 1:
                            duplicate_bytes = encoded_image
                        source_split = "train" if participant == 1 else "test"
                        filename = f"P{participant}_{label}_1.jpg"
                        processed_archive.writestr(
                            f"asl_processed/{source_split}/{label}/{filename}",
                            encoded_image,
                        )
                    if label == "A":
                        self.assertIsNotNone(duplicate_bytes)
                        processed_archive.writestr(
                            "asl_processed/test/A/P8_A_duplicate.jpg",
                            duplicate_bytes,
                        )

            with zipfile.ZipFile(archive_path, "w") as outer_archive:
                outer_archive.write(
                    inner_buffer,
                    "nested/ASL_Processed_Images.zip",
                )

            report = prepare_yolo_dataset(archive_path, output_path)

            self.assertEqual(report["source_images"], len(labels) * 3 + 1)
            self.assertEqual(report["duplicate_copies_removed"], 1)
            self.assertEqual(report["kept_images"], len(labels) * 3)
            self.assertEqual(report["class_counts"]["train"]["A"], 1)
            self.assertEqual(report["class_counts"]["val"]["A"], 1)
            self.assertEqual(report["class_counts"]["test"]["A"], 1)
            self.assertTrue((output_path / "manifest.csv").is_file())
            self.assertTrue((output_path / "dataset_report.json").is_file())

            split_hashes = {}
            for split in ("train", "val", "test"):
                split_hashes[split] = {
                    path.read_bytes()
                    for path in (output_path / split).rglob("*.jpg")
                }
            self.assertFalse(split_hashes["train"] & split_hashes["val"])
            self.assertFalse(split_hashes["train"] & split_hashes["test"])
            self.assertFalse(split_hashes["val"] & split_hashes["test"])
            self.assertEqual(
                len(list((output_path / "val").rglob("*.jpg"))),
                len(labels),
            )
            self.assertEqual(
                len(list((output_path / "test").rglob("*.jpg"))),
                len(labels),
            )

    def test_summarize_predictions_reports_topk_and_per_class_metrics(self):
        report = _summarize_predictions(
            ["A", "A", "B"],
            ["A", "B", "B"],
            [["A", "B"], ["B", "A"], ["B", "A"]],
            ["A", "B"],
        )

        self.assertEqual(report["samples"], 3)
        self.assertAlmostEqual(report["top1_accuracy"], 2 / 3)
        self.assertEqual(report["top5_accuracy"], 1.0)
        self.assertEqual(
            report["per_class_top1_accuracy"]["A"],
            {"correct": 1, "total": 2, "accuracy": 0.5},
        )

    def test_yolo_test_evaluation_includes_nested_class_images(self):
        labels = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set("0123456789"))

        class FakeIndices(list):
            def tolist(self):
                return list(self)

        class FakeProbabilities:
            @property
            def data(self):
                return self

            def topk(self, count):
                return SimpleNamespace(indices=FakeIndices(range(count)))

            def argmax(self):
                return SimpleNamespace(item=lambda: 0)

        class FakeModel:
            def __init__(self):
                self.source = None

            def predict(self, source, **kwargs):
                self.source = source
                self.options = kwargs
                names = dict(enumerate(labels))
                return (
                    SimpleNamespace(
                        path=image_path,
                        probs=FakeProbabilities(),
                        names=names,
                    )
                    for image_path in source
                )

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory)
            for label in labels:
                class_directory = dataset / "test" / label
                class_directory.mkdir(parents=True)
                (class_directory / "sample.jpg").write_bytes(b"placeholder")

            model = FakeModel()
            report = evaluate_yolo_test_set(
                model,
                dataset,
                image_size=160,
                batch_size=16,
                device="cpu",
            )

        self.assertEqual(len(model.source), len(labels))
        self.assertTrue(all(Path(path).parent.name in labels for path in model.source))
        self.assertTrue(model.options["stream"])
        self.assertEqual(report["samples"], len(labels))


if __name__ == "__main__":
    unittest.main()
