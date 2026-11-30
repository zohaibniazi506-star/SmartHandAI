"""Temporal helpers for turning handshape and motion predictions into text."""

from collections import deque
import math


SPELLING_CONFIDENCE_THRESHOLD = 0.70
RELEASE_SECONDS_TO_REPEAT = 0.5
MOTION_HISTORY_SECONDS = 1.5
MOTION_COOLDOWN_SECONDS = 0.45
MOTION_MATCH_THRESHOLD = 0.24
MOTION_SAMPLE_COUNT = 16


class FingerspellingBuffer:
    """Append stable letters once and provide basic text editing controls."""

    def __init__(self):
        self.text = ""
        self.last_committed_label = None
        self.hand_absent_since = None

    def update(self, label, confidence, hand_present, now):
        """Commit a confident static letter, or re-arm after a hand release."""
        if not hand_present:
            if self.hand_absent_since is None:
                self.hand_absent_since = now
            elif now - self.hand_absent_since >= RELEASE_SECONDS_TO_REPEAT:
                self.last_committed_label = None
            return None

        self.hand_absent_since = None
        if (
            label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            or label in "JZ"
            or confidence < SPELLING_CONFIDENCE_THRESHOLD
            or label == self.last_committed_label
        ):
            return None
        return self.commit(label)

    def commit_motion_letter(self, label):
        """Commit J or Z only when the motion recognizer observes its trace."""
        if label not in "JZ":
            raise ValueError("Only motion-based letters J and Z are supported.")
        return self.commit(label)

    def commit(self, label):
        """Append a letter once until a different letter or release occurs."""
        if label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            raise ValueError(f"Unsupported fingerspelling letter: {label!r}.")
        if label == self.last_committed_label:
            return None
        self.text += label
        self.last_committed_label = label
        return label

    def add_space(self):
        """Append a word separator when text is present."""
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def backspace(self):
        """Remove the most recently entered character."""
        self.text = self.text[:-1]

    def clear(self):
        """Clear the spelling buffer and its duplicate-letter latch."""
        self.text = ""
        self.last_committed_label = None
        self.hand_absent_since = None


class MotionLetterRecognizer:
    """Recognize rough J and Z fingertip traces from MediaPipe landmarks."""

    def __init__(self):
        self.index_history = deque()
        self.pinky_history = deque()
        self.cooldown_until = 0.0

    def reset(self):
        """Clear fingertip paths when the hand is lost."""
        self.index_history.clear()
        self.pinky_history.clear()

    @staticmethod
    def _distance(first, second):
        return math.hypot(first[0] - second[0], first[1] - second[1])

    @staticmethod
    def _is_extended(landmarks, tip_index, pip_index):
        wrist = (landmarks[0].x, landmarks[0].y)
        tip = (landmarks[tip_index].x, landmarks[tip_index].y)
        pip = (landmarks[pip_index].x, landmarks[pip_index].y)
        return (
            MotionLetterRecognizer._distance(wrist, tip)
            > MotionLetterRecognizer._distance(wrist, pip) * 1.12
        )

    @staticmethod
    def _resample_path(path, count):
        distances = [0.0]
        for index in range(1, len(path)):
            distances.append(
                distances[-1]
                + MotionLetterRecognizer._distance(path[index - 1], path[index])
            )
        if distances[-1] <= 0:
            return []

        sampled = []
        segment = 1
        for target in (
            distances[-1] * index / (count - 1)
            for index in range(count)
        ):
            while segment < len(distances) - 1 and distances[segment] < target:
                segment += 1
            start_distance = distances[segment - 1]
            end_distance = distances[segment]
            fraction = (
                0.0
                if end_distance == start_distance
                else (target - start_distance) / (end_distance - start_distance)
            )
            start = path[segment - 1]
            end = path[segment]
            sampled.append(
                (
                    start[0] + fraction * (end[0] - start[0]),
                    start[1] + fraction * (end[1] - start[1]),
                )
            )
        return sampled

    @staticmethod
    def _normalized_path(path):
        min_x = min(point[0] for point in path)
        max_x = max(point[0] for point in path)
        min_y = min(point[1] for point in path)
        max_y = max(point[1] for point in path)
        width = max_x - min_x
        height = max_y - min_y
        if width <= 0 or height <= 0:
            return []
        return [
            ((x - min_x) / width, (y - min_y) / height)
            for x, y in path
        ]

    @classmethod
    def _matches_template(cls, path, letter):
        if len(path) < 4:
            return False
        normalized = cls._normalized_path(path)
        if not normalized:
            return False

        if letter == "Z":
            templates = (
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
                ((1.0, 0.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            )
        else:
            templates = (
                (
                    (0.75, 0.0),
                    (0.75, 0.3),
                    (0.75, 0.65),
                    (0.6, 0.88),
                    (0.25, 0.9),
                ),
                (
                    (0.25, 0.0),
                    (0.25, 0.3),
                    (0.25, 0.65),
                    (0.4, 0.88),
                    (0.75, 0.9),
                ),
            )

        observed = cls._resample_path(normalized, MOTION_SAMPLE_COUNT)
        for template in templates:
            expected = cls._resample_path(
                cls._normalized_path(template),
                MOTION_SAMPLE_COUNT,
            )
            error = sum(
                cls._distance(actual, target)
                for actual, target in zip(observed, expected)
            ) / MOTION_SAMPLE_COUNT
            if error <= MOTION_MATCH_THRESHOLD:
                return True
        return False

    def _append_point(self, history, now, point, palm_width):
        history.append((now, point[0] / palm_width, point[1] / palm_width))
        while history and now - history[0][0] > MOTION_HISTORY_SECONDS:
            history.popleft()

    def _find_trace(self, history, letter, now):
        if len(history) < 6:
            return False
        current_time = history[-1][0]
        for start in range(len(history) - 5):
            duration = current_time - history[start][0]
            if not 0.35 <= duration <= 1.4:
                continue
            path = [
                (sample[1], sample[2])
                for sample in list(history)[start:]
            ]
            xs = [point[0] for point in path]
            ys = [point[1] for point in path]
            width = max(xs) - min(xs)
            height = max(ys) - min(ys)
            if letter == "Z" and (width < 0.8 or height < 0.35):
                continue
            if letter == "J" and (height < 0.7 or width < 0.18):
                continue
            if self._matches_template(path, letter):
                self.index_history.clear()
                self.pinky_history.clear()
                self.cooldown_until = now + MOTION_COOLDOWN_SECONDS
                return True
        return False

    def update(self, landmarks, frame_shape, now):
        """Return J or Z after an extended fingertip traces its rough path."""
        if len(landmarks) < 21:
            self.reset()
            return None
        height, width = frame_shape[:2]
        palm_width = math.hypot(
            (landmarks[5].x - landmarks[17].x) * width,
            (landmarks[5].y - landmarks[17].y) * height,
        )
        if not math.isfinite(palm_width) or palm_width < 1:
            self.reset()
            return None

        index_extended = self._is_extended(landmarks, 8, 6)
        pinky_extended = self._is_extended(landmarks, 20, 18)
        index_point = (landmarks[8].x * width, landmarks[8].y * height)
        pinky_point = (landmarks[20].x * width, landmarks[20].y * height)
        if index_extended and not pinky_extended:
            self._append_point(self.index_history, now, index_point, palm_width)
        else:
            self.index_history.clear()
        if pinky_extended and not index_extended:
            self._append_point(self.pinky_history, now, pinky_point, palm_width)
        else:
            self.pinky_history.clear()

        if now < self.cooldown_until:
            return None
        if index_extended and not pinky_extended:
            if self._find_trace(self.index_history, "Z", now):
                return "Z"
        if pinky_extended and not index_extended:
            if self._find_trace(self.pinky_history, "J", now):
                return "J"
        return None
