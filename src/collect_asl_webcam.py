"""Collect locally labeled ASL hand crops from the webcam."""

import argparse
import csv
from datetime import datetime
import os
import time

import cv2
import mediapipe as mp

if __package__:
    from .camera import find_camera, print_failure_help
    from .main import HAND_MODEL_PATH, crop_hand
else:
    from camera import find_camera, print_failure_help
    from main import HAND_MODEL_PATH, crop_hand


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "webcam_asl_captures")
VALID_LABELS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
CAPTURE_COOLDOWN_SECONDS = 0.75
WINDOW_TITLE = "SmartHand AI - ASL Data Collection"


def parse_arguments():
    """Parse collection options."""
    parser = argparse.ArgumentParser(
        description=(
            "Capture labeled, MediaPipe-cropped ASL hand images from a webcam. "
            "Images stay local and are not added to training automatically."
        )
    )
    parser.add_argument(
        "--split",
        choices=("test", "train"),
        default="test",
        help="Separate capture split (default: test).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (default: webcam_asl_captures).",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    if not os.path.isfile(HAND_MODEL_PATH):
        raise FileNotFoundError(
            f"MediaPipe hand model not found: {HAND_MODEL_PATH}."
        )

    session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(
        os.path.abspath(arguments.output),
        arguments.split,
        session_name,
    )
    os.makedirs(session_dir, exist_ok=False)

    camera = find_camera()
    if camera is None:
        print_failure_help()
        return 1

    counts = {label: 0 for label in sorted(VALID_LABELS)}
    manifest_path = os.path.join(session_dir, "manifest.csv")
    last_timestamp = -1
    last_capture_at = 0.0
    started_at = time.monotonic()

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        with (
            open(manifest_path, "w", newline="", encoding="utf-8") as manifest,
            mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker,
        ):
            writer = csv.writer(manifest)
            writer.writerow(
                ("filename", "label", "elapsed_seconds", "frame_width", "frame_height")
            )
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            selected_label = None
            print(f"Saving {arguments.split} examples to: {session_dir}")
            print(
                "Press a letter or digit to select its label, SPACE to capture "
                "a detected hand, and ESC to quit."
            )

            while True:
                success, frame = camera.read()
                if not success or frame is None:
                    print("Could not read a frame from the webcam.")
                    return 1

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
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

                crop = None
                hand_status = "No hand detected"
                if result.hand_landmarks:
                    cropped = crop_hand(frame, result.hand_landmarks[0])
                    if cropped is not None:
                        crop, (x0, y0, x1, y1) = cropped
                        hand_status = "Hand detected"
                        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)

                label_text = selected_label or "none"
                cv2.putText(
                    frame,
                    f"Label: {label_text}   Saved: "
                    f"{counts.get(selected_label, 0)}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    hand_status,
                    (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "Type label | SPACE capture | ESC quit",
                    (15, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow(WINDOW_TITLE, frame)

                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break

                key_character = chr(key).upper() if key != 255 else ""
                if key_character in VALID_LABELS:
                    selected_label = key_character
                    continue
                if key != ord(" ") or selected_label is None:
                    continue
                if crop is None:
                    print("No hand crop available; image was not saved.")
                    continue

                now = time.monotonic()
                if now - last_capture_at < CAPTURE_COOLDOWN_SECONDS:
                    continue

                counts[selected_label] += 1
                filename = f"{selected_label}_{counts[selected_label]:04d}.jpg"
                image_path = os.path.join(
                    session_dir,
                    selected_label,
                    filename,
                )
                os.makedirs(os.path.dirname(image_path), exist_ok=True)
                if not cv2.imwrite(image_path, crop):
                    counts[selected_label] -= 1
                    raise OSError(f"Could not save captured image: {image_path}")

                writer.writerow(
                    (
                        os.path.relpath(image_path, session_dir),
                        selected_label,
                        f"{now - started_at:.3f}",
                        width,
                        height,
                    )
                )
                manifest.flush()
                last_capture_at = now
                print(
                    f"Saved {selected_label}: "
                    f"{os.path.relpath(image_path, session_dir)}"
                )
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Capture session finished. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
