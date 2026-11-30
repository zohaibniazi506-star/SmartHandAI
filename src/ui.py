"""OpenCV dashboard rendering and mouse controls for the live ASL app."""

import textwrap

import cv2
import numpy as np


BACKGROUND = (24, 28, 38)
PANEL = (35, 41, 54)
CARD = (44, 52, 68)
TEXT = (235, 239, 246)
MUTED = (151, 164, 184)
ACCENT = (66, 208, 151)
HIGHLIGHT = (54, 194, 255)
WARNING = (72, 157, 245)


def _rounded_panel(image, first, second, color, radius=14):
    """Draw a filled rounded rectangle using OpenCV primitives."""
    x0, y0 = first
    x1, y1 = second
    radius = min(radius, (x1 - x0) // 2, (y1 - y0) // 2)
    cv2.rectangle(image, (x0 + radius, y0), (x1 - radius, y1), color, -1)
    cv2.rectangle(image, (x0, y0 + radius), (x1, y1 - radius), color, -1)
    for center in (
        (x0 + radius, y0 + radius),
        (x1 - radius, y0 + radius),
        (x0 + radius, y1 - radius),
        (x1 - radius, y1 - radius),
    ):
        cv2.circle(image, center, radius, color, -1)


def _draw_button(image, bounds, title, shortcut, fill):
    x0, y0, x1, y1 = bounds
    _rounded_panel(image, (x0, y0), (x1, y1), fill, radius=10)
    cv2.putText(
        image, title, (x0 + 14, y0 + 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.53, TEXT, 1, cv2.LINE_AA,
    )
    cv2.putText(
        image, shortcut, (x0 + 14, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.37, MUTED, 1, cv2.LINE_AA,
    )


def render_dashboard(frame, label, confidence, message, fps, motion_active=False):
    """Compose the camera preview, recognition status, text buffer, and controls."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("A three-channel BGR camera frame is required.")

    video_height, video_width = frame.shape[:2]
    padding = 18
    header_height = 58
    footer_height = 30
    sidebar_width = 310
    panel_gap = 16
    canvas_width = padding * 2 + video_width + panel_gap + sidebar_width
    canvas_height = header_height + padding + video_height + padding + footer_height
    canvas = np.full((canvas_height, canvas_width, 3), BACKGROUND, dtype=np.uint8)

    cv2.rectangle(canvas, (0, 0), (canvas_width, header_height), PANEL, -1)
    _rounded_panel(canvas, (padding, 12), (padding + 36, 46), ACCENT, radius=9)
    cv2.putText(
        canvas, "S", (padding + 10, 38),
        cv2.FONT_HERSHEY_SIMPLEX, 0.82, BACKGROUND, 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "SMARTHAND AI", (padding + 48, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.61, TEXT, 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "ASL FINGERSPELLING", (padding + 48, 46),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, MUTED, 1, cv2.LINE_AA,
    )

    live_x = canvas_width - padding - 92
    _rounded_panel(canvas, (live_x, 16), (canvas_width - padding, 42), CARD, radius=9)
    cv2.circle(canvas, (live_x + 14, 29), 4, ACCENT, -1, cv2.LINE_AA)
    cv2.putText(
        canvas, "LIVE", (live_x + 25, 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT, 1, cv2.LINE_AA,
    )

    video_x = padding
    video_y = header_height + padding
    canvas[video_y:video_y + video_height, video_x:video_x + video_width] = frame
    cv2.rectangle(
        canvas,
        (video_x - 1, video_y - 1),
        (video_x + video_width, video_y + video_height),
        CARD,
        1,
    )
    sidebar_x = video_x + video_width + panel_gap
    sidebar_right = canvas_width - padding
    sidebar_width = sidebar_right - sidebar_x

    card_y = video_y
    _rounded_panel(canvas, (sidebar_x, card_y), (sidebar_right, card_y + 138), CARD)
    cv2.putText(
        canvas, "CURRENT SIGN", (sidebar_x + 16, card_y + 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED, 1, cv2.LINE_AA,
    )
    display_label = str(label)
    sign_color = HIGHLIGHT if display_label not in ("No hand", "Uncertain - hold steady") else MUTED
    cv2.putText(
        canvas, display_label[:18], (sidebar_x + 16, card_y + 83),
        cv2.FONT_HERSHEY_SIMPLEX, 1.43 if len(display_label) <= 3 else 0.64,
        sign_color, 2, cv2.LINE_AA,
    )
    if display_label not in ("No hand", "Uncertain - hold steady"):
        percent = min(100.0, max(0.0, float(confidence)))
        cv2.putText(
            canvas, f"{percent:.0f}% confidence", (sidebar_x + 16, card_y + 111),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT, 1, cv2.LINE_AA,
        )
        bar_x0, bar_x1 = sidebar_x + 16, sidebar_right - 16
        cv2.rectangle(canvas, (bar_x0, card_y + 120), (bar_x1, card_y + 126), PANEL, -1)
        fill_x = bar_x0 + int((bar_x1 - bar_x0) * percent / 100)
        if fill_x > bar_x0:
            cv2.rectangle(canvas, (bar_x0, card_y + 120), (fill_x, card_y + 126), ACCENT, -1)
    else:
        cv2.putText(
            canvas, "Show one hand clearly", (sidebar_x + 16, card_y + 112),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, MUTED, 1, cv2.LINE_AA,
        )

    message_y = card_y + 150
    message_bottom = message_y + 122
    _rounded_panel(canvas, (sidebar_x, message_y), (sidebar_right, message_bottom), CARD)
    cv2.putText(
        canvas, "YOUR MESSAGE", (sidebar_x + 16, message_y + 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED, 1, cv2.LINE_AA,
    )
    visible_message = str(message)[-36:] or "Start fingerspelling..."
    lines = textwrap.wrap(visible_message, width=20, break_long_words=True)[:3]
    for line_index, line in enumerate(lines):
        cv2.putText(
            canvas, line, (sidebar_x + 16, message_y + 59 + line_index * 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.63, ACCENT, 1, cv2.LINE_AA,
        )
    cv2.putText(
        canvas, "Letter-by-letter • verify before use", (sidebar_x + 16, message_y + 106),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, MUTED, 1, cv2.LINE_AA,
    )

    controls_top = message_bottom + 13
    cv2.putText(
        canvas, "CONTROLS", (sidebar_x + 2, controls_top + 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.39, MUTED, 1, cv2.LINE_AA,
    )
    button_gap = 10
    button_width = (sidebar_width - button_gap) // 2
    button_height = 48
    buttons = {
        "space": (sidebar_x, controls_top + 25, sidebar_x + button_width, controls_top + 25 + button_height),
        "undo": (sidebar_x + button_width + button_gap, controls_top + 25, sidebar_right, controls_top + 25 + button_height),
        "clear": (sidebar_x, controls_top + 25 + button_height + 9, sidebar_x + button_width, controls_top + 25 + 2 * button_height + 9),
        "exit": (sidebar_x + button_width + button_gap, controls_top + 25 + button_height + 9, sidebar_right, controls_top + 25 + 2 * button_height + 9),
    }
    _draw_button(canvas, buttons["space"], "WORD SPACE", "SPACE", (47, 83, 87))
    _draw_button(canvas, buttons["undo"], "UNDO", "BACKSPACE", (68, 67, 57))
    _draw_button(canvas, buttons["clear"], "CLEAR", "C", (66, 55, 62))
    _draw_button(canvas, buttons["exit"], "EXIT", "Q / ESC", (59, 57, 70))

    footer_y = canvas_height - 18
    motion_text = "J/Z motion ready" if motion_active else "Hold a still letter • release to repeat"
    cv2.putText(
        canvas, motion_text, (padding, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED, 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, f"{max(0.0, float(fps)):.0f} FPS", (canvas_width - padding - 63, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED, 1, cv2.LINE_AA,
    )
    return canvas, buttons


def action_at(buttons, x, y):
    """Return a control action when the pointer is inside a button."""
    for action, (x0, y0, x1, y1) in buttons.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            return action
    return None
