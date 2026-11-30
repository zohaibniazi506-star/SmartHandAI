"""Run real-time ASL alphabet image classification using a webcam."""

import argparse
import math
import os
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

if __package__:
    from .camera import find_camera, print_failure_help
    from .fingerspelling import FingerspellingBuffer, MotionLetterRecognizer
    from .image_model import extract_features
    from .ui import action_at, render_dashboard
else:
    from camera import find_camera, print_failure_help
    from fingerspelling import FingerspellingBuffer, MotionLetterRecognizer
    from image_model import extract_features
    from ui import action_at, render_dashboard


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "asl_alphabet_model.pkl")
YOLO_MODEL_PATH = os.path.join(
    BASE_DIR,
    "runs",
    "classify",
    "asl_hg_yolo11n_20261123_205616",
    "weights",
    "best.pt",
)
HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
WINDOW_TITLE = "SmartHand AI - ASL Fingerspelling"
MAX_FAILED_FRAMES = 30
PROBABILITY_SMOOTHING_ALPHA = 0.60
PREDICTION_CONFIRMATION_FRAMES = 2
CONFIDENCE_SMOOTHING_ALPHA = 0.25
LOW_CONFIDENCE_CLEAR_FRAMES = 2
YOLO_IMAGE_SIZE = 160
MIN_PREDICTION_CONFIDENCE = 0.70
EXPECTED_YOLO_CLASSES = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set("0123456789")


def load_classifier(model_type):
    """Load the selected webcam classifier and its probability class order."""
    if model_type == "yolo":
        if not os.path.isfile(YOLO_MODEL_PATH):
            raise FileNotFoundError(
                f"Trained YOLO model not found: {YOLO_MODEL_PATH}. "
                "Train it with 'python src/train_yolo_classifier.py' first."
            )

        from ultralytics import YOLO

        model = YOLO(YOLO_MODEL_PATH)
        names = model.names
        classes = [
            str(names[index])
            for index in range(len(names))
        ]
        if len(classes) != 36 or set(classes) != EXPECTED_YOLO_CLASSES:
            raise ValueError(
                f"{YOLO_MODEL_PATH} must contain the 36 ASL letter and digit "
                f"classes; found {classes}."
            )
        return model, classes

    if model_type == "hog":
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained HOG model not found: {MODEL_PATH}. "
                "Train it with 'python src/train_model.py' first."
            )

        model = joblib.load(MODEL_PATH)
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise TypeError(
                f"{MODEL_PATH} is not a compatible ASL image classifier. "
                "Run 'python src/train_model.py' to create a compatible model."
            )
        return model, [str(label) for label in model.classes_]

    raise ValueError(f"Unsupported classifier type: {model_type}")


def predict_probabilities(model, model_type, hand_image):
    """Predict class probabilities for one BGR hand crop."""
    if model_type == "yolo":
        results = model.predict(
            source=[hand_image],
            imgsz=YOLO_IMAGE_SIZE,
            device="cpu",
            verbose=False,
        )
        if len(results) != 1 or results[0].probs is None:
            raise RuntimeError("YOLO did not return classification probabilities.")
        probabilities = (
            results[0].probs.data.detach().cpu().numpy().astype(np.float32)
        )
    elif model_type == "hog":
        features = extract_features(hand_image).reshape(1, -1)
        probabilities = np.asarray(
            model.predict_proba(features)[0],
            dtype=np.float32,
        )
    else:
        raise ValueError(f"Unsupported classifier type: {model_type}")

    if (
        probabilities.ndim != 1
        or probabilities.size == 0
        or not np.isfinite(probabilities).all()
    ):
        raise RuntimeError("The classifier returned invalid probabilities.")
    return probabilities


class PredictionStabilizer:
    """Smooth frame scores and require brief agreement before changing labels."""

    def __init__(self, classes):
        if not classes:
            raise ValueError("At least one prediction class is required.")
        self.classes = list(classes)
        self.smoothed_probabilities = None
        self.current_index = None
        self.current_confidence = 0.0
        self.candidate_index = None
        self.candidate_count = 0
        self.low_confidence_count = 0

    def reset(self):
        """Clear temporal state when the hand leaves the camera."""
        self.smoothed_probabilities = None
        self.current_index = None
        self.current_confidence = 0.0
        self.candidate_index = None
        self.candidate_count = 0
        self.low_confidence_count = 0

    def update(self, probabilities):
        """Return the stable label and its smoothed confidence."""
        probabilities = np.asarray(probabilities, dtype=np.float32)
        if (
            probabilities.ndim != 1
            or probabilities.size != len(self.classes)
            or not np.isfinite(probabilities).all()
        ):
            raise ValueError(
                "Prediction probabilities must be finite and match the classes."
            )

        if self.smoothed_probabilities is None:
            self.smoothed_probabilities = probabilities.copy()
        else:
            self.smoothed_probabilities += PROBABILITY_SMOOTHING_ALPHA * (
                probabilities - self.smoothed_probabilities
            )
        best_index = int(self.smoothed_probabilities.argmax())
        best_confidence = float(self.smoothed_probabilities[best_index])
        previous_index = self.current_index

        if best_confidence >= MIN_PREDICTION_CONFIDENCE:
            self.low_confidence_count = 0
            if best_index == self.candidate_index:
                self.candidate_count += 1
            else:
                self.candidate_index = best_index
                self.candidate_count = 1

            if self.candidate_count >= PREDICTION_CONFIRMATION_FRAMES:
                if self.current_index != best_index:
                    self.current_index = best_index
                    self.current_confidence = best_confidence
                else:
                    self.current_confidence += CONFIDENCE_SMOOTHING_ALPHA * (
                        best_confidence - self.current_confidence
                    )
        else:
            self.candidate_index = None
            self.candidate_count = 0

        if self.current_index is not None:
            current_probability = float(
                self.smoothed_probabilities[self.current_index]
            )
            if current_probability < MIN_PREDICTION_CONFIDENCE:
                self.low_confidence_count += 1
                if self.low_confidence_count >= LOW_CONFIDENCE_CLEAR_FRAMES:
                    self.current_index = None
                    self.current_confidence = 0.0
            else:
                self.low_confidence_count = 0

        if self.current_index is None:
            return "Uncertain - hold steady", best_confidence

        if self.current_index != previous_index:
            self.current_confidence = float(
                self.smoothed_probabilities[self.current_index]
            )
        else:
            current_probability = float(
                self.smoothed_probabilities[self.current_index]
            )
            self.current_confidence += CONFIDENCE_SMOOTHING_ALPHA * (
                current_probability - self.current_confidence
            )

        return (
            self.classes[self.current_index],
            self.current_confidence,
        )


def crop_hand(frame, landmarks):
    """Crop a padded square around a detected hand."""
    height, width = frame.shape[:2]
    points_x = [landmark.x * width for landmark in landmarks]
    points_y = [landmark.y * height for landmark in landmarks]

    span = max(max(points_x) - min(points_x), max(points_y) - min(points_y))
    if not math.isfinite(span) or span <= 0:
        return None

    padding = max(8, int(span * 0.2))
    side = int(math.ceil(span + 2 * padding))
    center_x = (min(points_x) + max(points_x)) / 2
    center_y = (min(points_y) + max(points_y)) / 2
    x0 = max(0, int(center_x - side / 2))
    y0 = max(0, int(center_y - side / 2))
    x1 = min(width, x0 + side)
    y1 = min(height, y0 + side)

    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1], (x0, y0, x1, y1)


def main():
    parser = argparse.ArgumentParser(
        description="Recognize static ASL letters and digits using a webcam."
    )
    parser.add_argument(
        "--model",
        choices=("yolo", "hog"),
        default="yolo",
        help="Classifier to use (default: trained YOLO model).",
    )
    arguments = parser.parse_args()

    if not os.path.isfile(HAND_MODEL_PATH):
        raise FileNotFoundError(
            f"MediaPipe hand model not found: {HAND_MODEL_PATH}."
        )

    model, classes = load_classifier(arguments.model)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    camera = find_camera()
    if camera is None:
        print_failure_help()
        return 1

    failed_frames = 0
    started_at = time.monotonic()
    last_timestamp = -1
    prediction_stabilizer = PredictionStabilizer(classes)
    fingerspelling_buffer = FingerspellingBuffer()
    motion_letter_recognizer = MotionLetterRecognizer()
    ui_state = {"buttons": {}, "action": None}
    previous_frame_time = started_at
    fps = 0.0

    def handle_mouse(event, x, y, flags, parameter):
        del flags, parameter
        if event == cv2.EVENT_LBUTTONUP:
            ui_state["action"] = action_at(ui_state["buttons"], x, y)

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(WINDOW_TITLE, handle_mouse)
            print(
                f"Using {arguments.model.upper()} classifier. "
                "Use the on-screen controls or SPACE, BACKSPACE, C, Q/ESC."
            )

            while True:
                success, frame = camera.read()
                if not success or frame is None:
                    failed_frames += 1
                    if failed_frames >= MAX_FAILED_FRAMES:
                        print(
                            "Stopped after too many camera frames failed. "
                            "The camera may have been unplugged or used by another app."
                        )
                        break
                    continue
                failed_frames = 0

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp = int((time.monotonic() - started_at) * 1000)
                if timestamp <= last_timestamp:
                    timestamp = last_timestamp + 1
                last_timestamp = timestamp
                result = landmarker.detect_for_video(image, timestamp)

                label = "No hand"
                confidence = 0.0
                hand_present = False
                motion_label = None
                if result.hand_landmarks:
                    cropped = crop_hand(frame, result.hand_landmarks[0])
                    if cropped is not None:
                        hand_present = True
                        hand_image, (x0, y0, x1, y1) = cropped
                        probabilities = predict_probabilities(
                            model,
                            arguments.model,
                            hand_image,
                        )
                        if probabilities.size != len(classes):
                            raise RuntimeError(
                                "The classifier probability count does not match "
                                "its class labels."
                            )
                        label, confidence = prediction_stabilizer.update(
                            probabilities
                        )
                        confidence *= 100
                        motion_label = motion_letter_recognizer.update(
                            result.hand_landmarks[0],
                            frame.shape,
                            timestamp / 1000,
                        )
                        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                    else:
                        prediction_stabilizer.reset()
                        motion_letter_recognizer.reset()
                else:
                    prediction_stabilizer.reset()
                    motion_letter_recognizer.reset()

                now = timestamp / 1000
                fingerspelling_buffer.update(
                    label,
                    confidence / 100,
                    hand_present,
                    now,
                )
                if motion_label is not None:
                    fingerspelling_buffer.commit_motion_letter(motion_label)
                    label = f"{motion_label} (motion)"
                    confidence = 0.0

                frame_duration = max(time.monotonic() - previous_frame_time, 1e-6)
                previous_frame_time = time.monotonic()
                measured_fps = 1.0 / frame_duration
                fps = measured_fps if fps == 0 else fps * 0.85 + measured_fps * 0.15
                dashboard, ui_state["buttons"] = render_dashboard(
                    frame,
                    label,
                    confidence,
                    fingerspelling_buffer.text,
                    fps,
                    motion_active=motion_label is not None,
                )
                cv2.imshow(WINDOW_TITLE, dashboard)

                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                key = cv2.waitKey(1) & 0xFF
                action = ui_state["action"]
                ui_state["action"] = None
                if key in (ord("q"), ord("Q"), 27) or action == "exit":
                    break
                if key == ord(" ") or action == "space":
                    fingerspelling_buffer.add_space()
                elif key in (8, 127) or action == "undo":
                    fingerspelling_buffer.backspace()
                elif key in (ord("c"), ord("C")) or action == "clear":
                    fingerspelling_buffer.clear()
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
