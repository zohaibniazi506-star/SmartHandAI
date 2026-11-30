import cv2
import mediapipe as mp
import os
import csv
import time

from camera import find_camera, print_failure_help


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "hand_landmarker.task"
)

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "dataset"
)


GESTURES = {
    "1": "thumbs_up",
    "2": "thumbs_down",
    "3": "open_palm",
    "4": "fist",
    "5": "peace",
    "6": "one_finger",
    "7": "ok"
}


GESTURE_DISPLAY = {
    "1": "1 - Thumbs Up",
    "2": "2 - Thumbs Down",
    "3": "3 - Open Palm",
    "4": "4 - Fist",
    "5": "5 - Peace",
    "6": "6 - One Finger",
    "7": "7 - OK"
}


# ============================================================
# CREATE DATASET FOLDERS
# ============================================================

for gesture in GESTURES.values():

    folder = os.path.join(
        DATASET_PATH,
        gesture
    )

    os.makedirs(
        folder,
        exist_ok=True
    )


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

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


# ============================================================
# LANDMARK EXTRACTION
# ============================================================

def extract_landmarks(hand):

    landmarks = []

    for landmark in hand:

        landmarks.append(landmark.x)
        landmarks.append(landmark.y)
        landmarks.append(landmark.z)

    return landmarks


# ============================================================
# DRAW HAND
# ============================================================

def draw_hand(frame, hand):

    height, width, _ = frame.shape

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    # Draw landmark points
    for landmark in hand:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    # Draw connections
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


# ============================================================
# START MEDIAPIPE
# ============================================================

with HandLandmarker.create_from_options(options) as landmarker:

    camera = find_camera()

    if camera is None:

        print_failure_help()

        raise SystemExit(1)

    timestamp = 0

    selected_gesture = None
    collecting = False
    sample_count = 0
    collection_target = 0
    session_start = 0

    while True:

        success, frame = camera.read()

        if not success:

            print("Could not read camera.")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Resize for a larger window
        frame = cv2.resize(
            frame,
            (1100, 700)
        )

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        timestamp += 1


        # ====================================================
        # DETECT HAND
        # ====================================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            draw_hand(
                frame,
                hand
            )

            # =================================================
            # COLLECT DATA
            # =================================================

            if collecting and selected_gesture:

                landmarks = extract_landmarks(
                    hand
                )

                folder = os.path.join(
                    DATASET_PATH,
                    selected_gesture
                )

                filename = os.path.join(
                    folder,
                    f"{sample_count}.csv"
                )

                with open(
                    filename,
                    "w",
                    newline=""
                ) as file:

                    writer = csv.writer(file)

                    writer.writerow(
                        landmarks
                    )

                sample_count += 1

                time.sleep(0.05)

                if sample_count >= collection_target:

                    collecting = False

                    print(
                        f"Finished: {selected_gesture}"
                    )


        # ====================================================
        # TITLE
        # ====================================================

        cv2.putText(
            frame,
            "SmartHand AI",
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3
        )


        # ====================================================
        # GESTURE MENU
        # ====================================================

        menu_x = 760
        menu_y = 100

        cv2.putText(
            frame,
            "SELECT GESTURE",
            (menu_x, menu_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2
        )

        y_position = menu_y + 45

        for key, gesture_name in GESTURE_DISPLAY.items():

            cv2.putText(
                frame,
                gesture_name,
                (menu_x, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2
            )

            y_position += 40


        # ====================================================
        # CURRENT GESTURE
        # ====================================================

        if selected_gesture:

            cv2.putText(
                frame,
                f"Selected: {selected_gesture}",
                (25, 590),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )


        # ====================================================
        # SAMPLE COUNTER
        # ====================================================

        cv2.putText(
            frame,
            f"Samples: {max(0, sample_count - session_start)}/200",
            (25, 625),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # ====================================================
        # STATUS
        # ====================================================

        if collecting:

            cv2.putText(
                frame,
                "COLLECTING...",
                (25, 660),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "Press 1-7 to start | Q to quit",
                (760, 640),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )


        # ====================================================
        # SHOW WINDOW
        # ====================================================

        cv2.imshow(
            "SmartHand AI - Dataset Collection",
            frame
        )


        # ====================================================
        # KEYBOARD
        # ====================================================

        key = cv2.waitKey(1) & 0xFF

        # Quit
        if key == ord("q"):

            break


        # Select gesture
        if chr(key) in GESTURES:

            selected_gesture = GESTURES[
                chr(key)
            ]

            gesture_folder = os.path.join(
                DATASET_PATH,
                selected_gesture
            )

            existing_numbers = []
            for existing_name in os.listdir(gesture_folder):
                stem, extension = os.path.splitext(existing_name)
                if extension.lower() == ".csv" and stem.isdigit():
                    existing_numbers.append(int(stem))

            sample_count = max(existing_numbers, default=-1) + 1
            session_start = sample_count
            collection_target = sample_count + 200
            collecting = True

            print(
                f"Collecting: {selected_gesture}"
            )


    camera.release()

cv2.destroyAllWindows()