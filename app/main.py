from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.camera import CameraStream
from app.dataset_registry import ensure_static_training, get_dataset, warn_if_not_supported
from app.hand_detector import HandDetector
from app.predictor import Predictor
from app.text_builder import TextBuilder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass
class UiButton:
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    fill_color: tuple[int, int, int]
    text_color: tuple[int, int, int]

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prototipo de reconocimiento de senas.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    start_parser = subparsers.add_parser("start", help="Inicia la prediccion en vivo con camara.")
    start_parser.add_argument("--dataset", required=True)
    start_parser.add_argument("--threshold", type=float, default=0.65)
    start_parser.add_argument("--camera-index", type=int, default=0)

    collect_parser = subparsers.add_parser("collect", help="Recolecta imagenes o video para un label.")
    collect_parser.add_argument("--dataset", required=True)
    collect_parser.add_argument("--label", required=True)
    collect_parser.add_argument("--camera-index", type=int, default=0)
    collect_parser.add_argument("--mode", choices=["images", "video"], default="images")

    return parser


def dataset_model_dir(dataset: str) -> Path:
    return MODELS_DIR / dataset / "static"


def draw_panel(frame: np.ndarray, top_left: tuple[int, int], bottom_right: tuple[int, int], color: tuple[int, int, int], alpha: float) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_button(frame: np.ndarray, button: UiButton) -> None:
    cv2.rectangle(frame, (button.x1, button.y1), (button.x2, button.y2), button.fill_color, -1)
    cv2.rectangle(frame, (button.x1, button.y1), (button.x2, button.y2), (255, 255, 255), 1)
    text_size, _ = cv2.getTextSize(button.label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    text_x = button.x1 + (button.x2 - button.x1 - text_size[0]) // 2
    text_y = button.y1 + (button.y2 - button.y1 + text_size[1]) // 2
    cv2.putText(frame, button.label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, button.text_color, 2, cv2.LINE_AA)


def make_buttons(frame_width: int) -> tuple[UiButton, UiButton]:
    restart_button = UiButton("Reiniciar", frame_width - 250, 18, frame_width - 130, 58, (36, 101, 185), (255, 255, 255))
    close_button = UiButton("Cerrar", frame_width - 120, 18, frame_width - 20, 58, (36, 36, 48), (255, 255, 255))
    return restart_button, close_button


def draw_live_ui(
    frame: np.ndarray,
    dataset_name: str,
    predicted_label: str | None,
    confidence: float,
    threshold: float,
    accumulated_text: str,
    top_predictions: list[tuple[str, float]],
    restart_button: UiButton,
    close_button: UiButton,
) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    draw_panel(annotated, (0, 0), (width, 86), (20, 26, 34), 0.72)
    draw_panel(annotated, (16, 100), (width - 16, 190), (20, 26, 34), 0.58)
    draw_panel(annotated, (width - 250, 210), (width - 16, 360), (20, 26, 34), 0.58)
    draw_panel(annotated, (16, height - 110), (width - 16, height - 16), (15, 19, 27), 0.68)

    cv2.putText(annotated, "Sign Translator", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Dataset activo: {dataset_name}", (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (148, 180, 255), 2, cv2.LINE_AA)

    draw_button(annotated, restart_button)
    draw_button(annotated, close_button)

    cv2.putText(annotated, f"Clase: {predicted_label or '-'}", (30, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (239, 244, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Confianza: {confidence:.2f}", (30, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (102, 230, 190), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Umbral: {threshold:.2f}", (260, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 210, 112), 2, cv2.LINE_AA)

    cv2.putText(annotated, "Top 3", (width - 230, 238), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    for index, (label, score) in enumerate(top_predictions[:3], start=1):
        cv2.putText(
            annotated,
            f"{index}. {label:<7} {score:.2f}",
            (width - 230, 238 + index * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.67,
            (195, 220, 255) if index == 1 else (222, 228, 235),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(annotated, "Texto acumulado", (30, height - 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (149, 179, 255), 2, cv2.LINE_AA)
    display_text = accumulated_text or "-"
    cv2.putText(annotated, display_text, (30, height - 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    return annotated


def run_live_prediction(dataset: str, threshold: float, camera_index: int) -> None:
    if threshold < 0 or threshold > 1:
        raise ValueError("--threshold debe estar entre 0.0 y 1.0.")

    dataset_config = get_dataset(dataset)
    warning = warn_if_not_supported(dataset_config)
    if warning:
        print(warning)
    ensure_static_training(dataset_config, "static")

    model_dir = dataset_model_dir(dataset_config.name)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"No existe un modelo entrenado para '{dataset_config.name}'. "
            f"Ejecuta: .\\launcher.ps1 train --dataset {dataset_config.name} --mode static"
        )

    predictor = Predictor(model_dir)
    if any(label.endswith("_test") for label in predictor.metadata.get("labels", [])):
        print("Advertencia: el modelo actual fue entrenado con labels de test mal resueltos. Conviene reprocesar y reentrenar asl_alphabet.")
    camera = CameraStream(camera_index=camera_index)
    detector = None
    text_builder = TextBuilder()
    restart_requested = False
    close_requested = False
    restart_button: UiButton | None = None
    close_button: UiButton | None = None

    try:
        camera.open()
        detector = HandDetector(static_image_mode=False)
        window_name = "sign-translator"

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            nonlocal restart_requested, close_requested
            if event != cv2.EVENT_LBUTTONDOWN or restart_button is None or close_button is None:
                return
            if restart_button.contains(x, y):
                restart_requested = True
            elif close_button.contains(x, y):
                close_requested = True

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, on_mouse)

        while True:
            frame = camera.read()
            frame = cv2.flip(frame, 1)
            detection = detector.detect(frame)
            predicted_label = None
            confidence = 0.0
            top_predictions: list[tuple[str, float]] = []

            if detection.landmarks is not None:
                predicted_label, confidence = predictor.predict_landmarks(detection.landmarks)
                top_predictions = predictor.predict_top_k(detection.landmarks, k=3)

            text_builder.update(predicted_label, confidence, threshold)
            if not top_predictions and predicted_label is not None:
                top_predictions = [(predicted_label, confidence)]

            restart_button, close_button = make_buttons(frame.shape[1])
            annotated = draw_live_ui(
                detection.annotated_frame,
                dataset_config.name.upper(),
                predicted_label,
                confidence,
                threshold,
                text_builder.text,
                top_predictions,
                restart_button,
                close_button,
            )

            if restart_requested:
                text_builder.clear()
                restart_requested = False

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in {ord("q"), 27} or close_requested:
                break
            if key in {ord("c"), ord("r")}:
                text_builder.clear()
    finally:
        camera.release()
        if detector is not None:
            detector.close()
        cv2.destroyAllWindows()


def collect_samples(dataset: str, label: str, camera_index: int, mode: str) -> None:
    if not label.strip():
        raise ValueError("--label no puede estar vacio.")

    dataset_config = get_dataset(dataset)
    warning = warn_if_not_supported(dataset_config)
    if warning:
        print(warning)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    target_dir = dataset_config.raw_path.parent / "collected" / label
    target_dir.mkdir(parents=True, exist_ok=True)

    camera = CameraStream(camera_index=camera_index)
    camera.open()
    writer = None
    video_path = None
    recorded_frames = 0
    image_count = len(list(target_dir.glob("*.jpg")))

    try:
        while True:
            frame = camera.read()
            frame = cv2.flip(frame, 1)
            preview = frame.copy()
            cv2.putText(preview, f"Dataset: {dataset_config.name.upper()}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(preview, f"Label: {label}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if mode == "video":
                controls_text = "Q: salir | R: iniciar/detener video"
            else:
                controls_text = "Q: salir | C: capturar imagen | R: iniciar/detener video"
            cv2.putText(preview, controls_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if writer is not None:
                writer.write(frame)
                recorded_frames += 1
                cv2.putText(preview, f"Grabando video: {recorded_frames} frames", (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("collect-signs", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c") and mode == "images":
                image_path = target_dir / f"{timestamp}-{image_count:04d}.jpg"
                cv2.imwrite(str(image_path), frame)
                image_count += 1

            if key == ord("r"):
                if writer is None:
                    video_path = target_dir / f"{timestamp}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        writer = None
                        raise RuntimeError(f"No se pudo crear el archivo de video en {video_path}.")
                    recorded_frames = 0
                else:
                    writer.release()
                    writer = None
                    recorded_frames = 0
    finally:
        if writer is not None:
            writer.release()
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "start":
        run_live_prediction(dataset=args.dataset, threshold=args.threshold, camera_index=args.camera_index)
    elif args.command == "collect":
        collect_samples(dataset=args.dataset, label=args.label, camera_index=args.camera_index, mode=args.mode)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Ejecucion cancelada por el usuario.")
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
