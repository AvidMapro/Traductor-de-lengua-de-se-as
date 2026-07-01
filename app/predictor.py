from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.feature_extractor import FEATURE_COLUMNS, normalize_landmarks


class Predictor:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        model_path = model_dir / "model.joblib"
        encoder_path = model_dir / "label_encoder.joblib"
        if not model_path.exists() or not encoder_path.exists():
            raise FileNotFoundError(
                f"No se encontro un modelo entrenado en {model_dir}. "
                "Ejecuta: .\\launcher.ps1 train --dataset <asl|lsec> --mode static"
            )

        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)
        metadata_path = model_dir / "metadata.json"
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    def predict_landmarks(self, landmarks: np.ndarray) -> tuple[str, float]:
        features = pd.DataFrame([normalize_landmarks(landmarks)], columns=FEATURE_COLUMNS)
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]
            best_index = int(np.argmax(probabilities))
            label = self.label_encoder.inverse_transform([best_index])[0]
            return str(label), float(probabilities[best_index])

        predicted_index = int(self.model.predict(features)[0])
        label = self.label_encoder.inverse_transform([predicted_index])[0]
        return str(label), 1.0

    def predict_top_k(self, landmarks: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        features = pd.DataFrame([normalize_landmarks(landmarks)], columns=FEATURE_COLUMNS)
        if not hasattr(self.model, "predict_proba"):
            label, confidence = self.predict_landmarks(landmarks)
            return [(label, confidence)]

        probabilities = self.model.predict_proba(features)[0]
        top_indices = np.argsort(probabilities)[::-1][:k]
        labels = self.label_encoder.inverse_transform(top_indices)
        return [(str(label), float(probabilities[index])) for label, index in zip(labels, top_indices)]
