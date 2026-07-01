from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from app.runtime_utils import suppress_native_stderr


@dataclass
class DetectionResult:
    landmarks: np.ndarray | None
    handedness: str | None
    annotated_frame: np.ndarray


class HandDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        with suppress_native_stderr():
            self._hands = self._mp_hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with suppress_native_stderr():
            result = self._hands.process(frame_rgb)
        annotated = frame_bgr.copy()

        if not result.multi_hand_landmarks:
            return DetectionResult(landmarks=None, handedness=None, annotated_frame=annotated)

        hand_landmarks = result.multi_hand_landmarks[0]
        handedness = None
        if result.multi_handedness:
            handedness = result.multi_handedness[0].classification[0].label

        self._mp_drawing.draw_landmarks(
            annotated,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
        )

        coords: list[float] = []
        for landmark in hand_landmarks.landmark:
            coords.extend((landmark.x, landmark.y, landmark.z))

        return DetectionResult(
            landmarks=np.asarray(coords, dtype=np.float32),
            handedness=handedness,
            annotated_frame=annotated,
        )

    def close(self) -> None:
        self._hands.close()
