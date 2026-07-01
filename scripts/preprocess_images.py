from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2

from app.feature_extractor import (
    ExtractedSample,
    dataframe_from_samples,
    infer_dataset_label,
    normalize_landmarks,
    relative_source_path,
    save_features,
)
from app.dataset_registry import ensure_static_image_pipeline, get_dataset, warn_if_not_supported
from app.hand_detector import HandDetector
from app.runtime_utils import suppress_native_stderr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extrae landmarks desde imagenes.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-dir", default=None, help="Directorio de entrada. Si no se define, usa datasets/<dataset>/raw.")
    parser.add_argument("--output", default=None, help="Archivo de salida CSV o Parquet.")
    parser.add_argument("--progress-every", type=int, default=50, help="Frecuencia de reporte de progreso.")
    return parser


def collect_image_paths(input_dir: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions]


def safe_relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def format_eta(start_time: float, processed: int, total: int) -> str:
    if processed <= 0:
        return "calculando"
    elapsed = time.perf_counter() - start_time
    remaining = max(total - processed, 0)
    seconds = int((elapsed / processed) * remaining)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def write_summary(dataset_name: str, summary: dict[str, object]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"{dataset_name}_preprocess_images_summary.json"
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def preprocess_images_with_progress(
    image_paths: list[Path],
    detector: HandDetector,
    progress_every: int,
    valid_labels: tuple[str, ...],
) -> tuple[list[ExtractedSample], dict[str, object]]:
    total = len(image_paths)
    samples: list[ExtractedSample] = []
    no_hand: list[str] = []
    errors: list[dict[str, str]] = []
    start_time = time.perf_counter()
    last_label = ""

    print(f"Imagenes encontradas: {total}", flush=True)
    for index, image_path in enumerate(image_paths, start=1):
        label = infer_dataset_label(image_path, valid_labels)
        last_label = label
        try:
            frame = cv2.imread(str(image_path))
            if frame is None:
                errors.append({"source_path": relative_source_path(image_path), "error": "OpenCV no pudo leer la imagen"})
                continue

            detection = detector.detect(frame)
            if detection.landmarks is None:
                no_hand.append(relative_source_path(image_path))
                continue

            samples.append(
                ExtractedSample(
                    label=label,
                    source_path=relative_source_path(image_path),
                    handedness=detection.handedness or "unknown",
                    features=normalize_landmarks(detection.landmarks),
                )
            )
        except Exception as exc:
            errors.append({"source_path": relative_source_path(image_path), "error": str(exc)})

        if index == 1 or index == total or index % max(progress_every, 1) == 0:
            percent = (index / total) * 100
            eta = format_eta(start_time, index, total)
            print(
                f"[{index}/{total}] {percent:5.1f}% | clase={last_label} | "
                f"ok={len(samples)} | sin_mano={len(no_hand)} | errores={len(errors)} | eta={eta}",
                flush=True,
            )

    elapsed_seconds = round(time.perf_counter() - start_time, 2)
    summary: dict[str, object] = {
        "total_images": total,
        "processed_ok": len(samples),
        "no_hand_detected": len(no_hand),
        "errors": len(errors),
        "elapsed_seconds": elapsed_seconds,
        "no_hand_samples": no_hand[:100],
        "error_samples": errors[:100],
    }
    return samples, summary


def main() -> None:
    args = build_parser().parse_args()
    dataset = get_dataset(args.dataset)
    warning = warn_if_not_supported(dataset)
    if warning:
        print(warning)
    ensure_static_image_pipeline(dataset)

    if args.input_dir:
        input_dir = Path(args.input_dir)
    elif dataset.name == "lsec_custom" and (dataset.raw_path.parent / "collected").exists():
        input_dir = dataset.raw_path.parent / "collected"
    else:
        input_dir = dataset.raw_path
    output_path = Path(args.output) if args.output else dataset.processed_path / "landmarks_images.parquet"

    if not input_dir.exists():
        if dataset.name == "asl_alphabet":
            raise FileNotFoundError(
                f"No existe el dataset ASL en {input_dir}. Ejecuta: .\\launcher.ps1 download --dataset asl_alphabet"
            )
        raise FileNotFoundError(
            f"No existe el dataset {dataset.name} en {input_dir}. Recolecta datos con: "
            ".\\launcher.ps1 collect --dataset lsec --label hola"
        )

    image_paths = collect_image_paths(input_dir)
    if not image_paths:
        relative_input = input_dir.relative_to(PROJECT_ROOT) if input_dir.is_relative_to(PROJECT_ROOT) else input_dir
        if dataset.name == "asl_alphabet":
            raise FileNotFoundError(
                f"No se encontraron imagenes ASL en {relative_input}. Ejecuta: .\\launcher.ps1 download --dataset asl_alphabet"
            )
        raise FileNotFoundError(
            f"No se encontraron imagenes para {dataset.name} en {relative_input}. Ejecuta: "
            ".\\launcher.ps1 collect --dataset lsec --label hola"
        )

    with suppress_native_stderr():
        detector = HandDetector(static_image_mode=True)
        try:
            samples, summary = preprocess_images_with_progress(
                image_paths,
                detector,
                args.progress_every,
                dataset.label_values,
            )
        finally:
            detector.close()

    df = dataframe_from_samples(samples)
    save_features(df, output_path)
    summary["output_file"] = safe_relative_path(output_path)
    summary_path = write_summary(dataset.name, summary)
    if image_paths and df.empty:
        print("No se detectaron manos en las imagenes. Se genero un archivo vacio con columnas validas.")
    print("Resumen final:")
    print(f"  total de imagenes: {summary['total_images']}")
    print(f"  procesadas correctamente: {summary['processed_ok']}")
    print(f"  sin mano detectada: {summary['no_hand_detected']}")
    print(f"  errores: {summary['errors']}")
    print(f"Archivo generado: {output_path}")
    print(f"Resumen generado: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Ejecucion cancelada por el usuario.")
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
