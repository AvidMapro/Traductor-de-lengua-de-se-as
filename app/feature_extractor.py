from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from app.hand_detector import HandDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = [f"{axis}{idx}" for idx in range(21) for axis in ("x", "y", "z")]
METADATA_COLUMNS = ["label", "source_path", "handedness"]


@dataclass
class ExtractedSample:
    label: str
    source_path: str
    handedness: str
    features: np.ndarray


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    reshaped = landmarks.reshape(21, 3).copy()
    wrist = reshaped[0]
    reshaped[:, :2] -= wrist[:2]
    scale = np.max(np.linalg.norm(reshaped[:, :2], axis=1))
    if scale > 0:
        reshaped[:, :2] /= scale
        reshaped[:, 2] /= scale
    return reshaped.flatten()


def build_record(sample: ExtractedSample) -> dict[str, object]:
    row = {
        "label": sample.label,
        "source_path": sample.source_path,
        "handedness": sample.handedness,
    }
    row.update(dict(zip(FEATURE_COLUMNS, sample.features.tolist())))
    return row


def dataframe_from_samples(samples: list[ExtractedSample]) -> pd.DataFrame:
    columns = METADATA_COLUMNS + FEATURE_COLUMNS
    return pd.DataFrame([build_record(sample) for sample in samples], columns=columns)


def save_features(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(output_path, index=False)
    elif suffix == ".csv":
        df.to_csv(output_path, index=False)
    else:
        raise ValueError("El archivo de salida debe terminar en .csv o .parquet.")
    return output_path


def relative_source_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def infer_dataset_label(image_path: Path, valid_labels: tuple[str, ...]) -> str:
    if not valid_labels:
        return image_path.parent.name

    valid_set = {label.lower(): label for label in valid_labels}
    for part in reversed(image_path.parts):
        normalized = part.lower()
        if normalized in valid_set:
            return valid_set[normalized]

    stem_prefix = image_path.stem.split("_", 1)[0].lower()
    if stem_prefix in valid_set:
        return valid_set[stem_prefix]

    return image_path.parent.name


def extract_from_image_paths(image_paths: list[Path], detector: HandDetector) -> list[ExtractedSample]:
    samples: list[ExtractedSample] = []
    for image_path in image_paths:
        label = image_path.parent.name
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        detection = detector.detect(frame)
        if detection.landmarks is None:
            continue
        samples.append(
            ExtractedSample(
                label=label,
                source_path=relative_source_path(image_path),
                handedness=detection.handedness or "unknown",
                features=normalize_landmarks(detection.landmarks),
            )
        )
    return samples


def extract_from_video_paths(
    video_paths: list[Path],
    detector: HandDetector,
    frame_step: int = 3,
) -> list[ExtractedSample]:
    samples: list[ExtractedSample] = []
    for video_path in video_paths:
        label = video_path.parent.name
        capture = cv2.VideoCapture(str(video_path))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_step != 0:
                frame_index += 1
                continue
            detection = detector.detect(frame)
            if detection.landmarks is not None:
                samples.append(
                    ExtractedSample(
                        label=label,
                        source_path=f"{relative_source_path(video_path)}#frame={frame_index}",
                        handedness=detection.handedness or "unknown",
                        features=normalize_landmarks(detection.landmarks),
                    )
                )
            frame_index += 1
        capture.release()
    return samples
