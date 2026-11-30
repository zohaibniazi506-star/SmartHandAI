"""
Shared webcam opener for SmartHandAI.

Tries camera indexes 0, 1, and 2. On Windows it tries DirectShow first,
then the default OpenCV backend. A camera is returned only after it
opens and delivers one real frame.
"""

import sys

import cv2


CAMERA_INDICES = (0, 1, 2)


def backend_attempts():
    """On Windows, try DirectShow, then the default backend."""
    attempts = []

    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        attempts.append(("DirectShow", cv2.CAP_DSHOW))

    # None means "let OpenCV pick the default backend".
    attempts.append(("default", None))
    return attempts


def open_capture(index, backend_flag):
    """Open one camera index with one backend."""
    if backend_flag is None:
        return cv2.VideoCapture(index)
    return cv2.VideoCapture(index, backend_flag)


def try_camera(index, backend_name, backend_flag):
    """
    Try one camera index.

    Returns an open capture, or None if this attempt failed.
    """
    print(f"Trying camera index {index} with the {backend_name} backend...")

    camera = open_capture(index, backend_flag)

    if not camera.isOpened():
        print(
            f"  Could not open camera index {index} "
            f"with the {backend_name} backend."
        )
        camera.release()
        return None

    success, frame = camera.read()
    if not success or frame is None:
        print(
            f"  Camera index {index} opened with the {backend_name} backend, "
            "but the first frame could not be read."
        )
        camera.release()
        return None

    height, width = frame.shape[:2]
    print(
        f"  Working camera found: index {index}, "
        f"{backend_name} backend, frame size {width} x {height}."
    )
    return camera


def find_camera():
    """Return the first working webcam, or None."""
    for backend_name, backend_flag in backend_attempts():
        for index in CAMERA_INDICES:
            camera = try_camera(index, backend_name, backend_flag)
            if camera is not None:
                return camera

    return None


def print_failure_help():
    """Tell the user what to check when no camera can be opened."""
    print()
    print("No working camera was found on indexes 0, 1, or 2.")
    print("Things to check:")
    print("  1. Close other apps that may be using the webcam (Zoom, Teams, a browser tab).")
    print("  2. Windows Settings > Privacy & security > Camera:")
    print("     turn on Camera access, and allow desktop apps to use the camera.")
    print("  3. Make sure the webcam is enabled and not covered.")
    print("  4. If you use an external webcam, plug it in and run this script again.")
