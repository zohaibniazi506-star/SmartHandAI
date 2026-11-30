"""
SmartHandAI camera test.

Opens the laptop webcam with OpenCV and shows a mirrored live picture.
This script does not use MediaPipe or the sign-language model.
It only checks that the webcam can be opened and that frames can be read.

How to stop the window:
    Press Q or ESC, or click the window's close button.
"""

import cv2

from camera import find_camera, print_failure_help


WINDOW_TITLE = "SmartHandAI - Camera Test"
# Stop if this many frames in a row cannot be read.
MAX_FAILED_FRAMES = 30


def should_quit(key):
    """Return True when the user presses Q or ESC."""
    return key in (ord("q"), ord("Q"), 27)


def main():
    print("SmartHandAI camera test")
    print("Looking for a webcam. This can take a few seconds on Windows.")
    print("When the window opens, press Q or ESC to close it.")
    print()

    camera = find_camera()
    if camera is None:
        print_failure_help()
        return 1

    print()
    print(f"Showing live video in '{WINDOW_TITLE}'.")
    print("Press Q or ESC to exit.")

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    failed_frames = 0

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                failed_frames += 1
                print(
                    f"Could not read a camera frame "
                    f"({failed_frames} in a row)."
                )
                if failed_frames >= MAX_FAILED_FRAMES:
                    print(
                        "Stopped because too many frames failed in a row. "
                        "The camera may have been unplugged or taken by another app."
                    )
                    return 1
                continue

            failed_frames = 0

            # 1 flips left-to-right so the preview matches a mirror.
            frame = cv2.flip(frame, 1)
            cv2.imshow(WINDOW_TITLE, frame)

            # The user closed the window with the X button.
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                print("Camera window closed.")
                break

            key = cv2.waitKey(1) & 0xFF
            if should_quit(key):
                print("Camera test closed.")
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
