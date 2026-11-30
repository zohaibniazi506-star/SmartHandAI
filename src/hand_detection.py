import os

from camera import find_camera, print_failure_help
import time

import cv2
import mediapipe as mp

from camera import find_camera, print_failure_help


# --------------------------------------------------
# MODEL PATH
# --------------------------------------------------

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "hand_landmarker.task"
)


# --------------------------------------------------
# MEDIAPIPE SETUP
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# --------------------------------------------------
# START HAND LANDMARKER
# --------------------------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    print("SmartHandAI hand detection")
    print("Looking for a webcam. This can take a few seconds on Windows.")
    print("When the window opens, hold one hand in view. Press Q or ESC to close it.")
    print()

    camera = find_camera()

    if camera is None:
        print_failure_help()
        raise SystemExit(1)

    print()
    print("Showing live video in 'SmartHand AI - Hand Detection'.")
    print("Green dots are the 21 hand landmarks. Press Q or ESC to exit.")

    window_title = "SmartHand AI - Hand Detection"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    # MediaPipe video mode needs a clock that only moves forward, in milliseconds.
    started_at = time.monotonic()
    last_timestamp = -1
    failed_frames = 0

    while True:

        success, frame = camera.read()

        if not success or frame is None:
            failed_frames += 1
            print(f"Could not read a camera frame ({failed_frames} in a row).")
            if failed_frames >= 30:
                print(
                    "Stopped because too many frames failed in a row. "
                    "The camera may have been unplugged or taken by another app."
                )
                break
            continue

        failed_frames = 0

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert to MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect hand
        frame_timestamp = int((time.monotonic() - started_at) * 1000)
        if frame_timestamp <= last_timestamp:
            frame_timestamp = last_timestamp + 1
        last_timestamp = frame_timestamp

        result = landmarker.detect_for_video(
            mp_image,
            frame_timestamp
        )

        # --------------------------------------------------
        # DRAW LANDMARKS
        # --------------------------------------------------

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                height, width, _ = frame.shape

                # Draw all 21 landmarks
                for index, landmark in enumerate(hand):

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                    # Display landmark number
                    cv2.putText(
                        frame,
                        str(index),
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1
                    )

                # Draw connections
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20),
                    (0, 17)
                ]

                for start, end in connections:

                    x1 = int(hand[start].x * width)
                    y1 = int(hand[start].y * height)

                    x2 = int(hand[end].x * width)
                    y2 = int(hand[end].y * height)

                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

        # --------------------------------------------------
        # INFORMATION ON SCREEN
        # --------------------------------------------------

        cv2.putText(
            frame,
            "SmartHand AI",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Press Q to exit",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Show camera
        cv2.imshow(
            window_title,
            frame
        )

        if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            print("Hand detection window closed.")
            break

        # Exit with Q or ESC
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            print("Hand detection closed.")
            break

    camera.release()

cv2.destroyAllWindows()