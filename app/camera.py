from __future__ import annotations

import os

import cv2


class CameraStream:
    """Small wrapper around OpenCV camera capture."""

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(self.camera_index, backend)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.capture.isOpened():
            raise RuntimeError(
                f"No se pudo abrir la camara en el indice {self.camera_index}. "
                "Verifica que la camara este conectada, que Windows permita el acceso y que otra app no la este usando."
            )

    def read(self):
        if self.capture is None:
            raise RuntimeError("La camara no esta abierta.")
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError("No se pudo leer un frame de la camara.")
        return frame

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
