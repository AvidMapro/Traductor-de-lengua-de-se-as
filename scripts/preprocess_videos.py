from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

from app.feature_extractor import dataframe_from_samples, extract_from_video_paths, save_features
from app.hand_detector import HandDetector
from app.dataset_registry import get_dataset, warn_if_not_supported


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extrae landmarks desde videos.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-dir", default=None, help="Directorio de entrada. Si no se define, usa datasets/<dataset>/raw o collected.")
    parser.add_argument("--output", default=None, help="Archivo de salida CSV o Parquet.")
    parser.add_argument("--frame-step", type=int, default=3)
    return parser


def collect_video_paths(input_dir: Path) -> list[Path]:
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    return [path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions]


def main() -> None:
    args = build_parser().parse_args()
    dataset = get_dataset(args.dataset)
    warning = warn_if_not_supported(dataset)
    if warning:
        print(warning)

    if args.input_dir:
        input_dir = Path(args.input_dir)
    else:
        raw_dir = dataset.raw_path
        collected_dir = raw_dir.parent / "collected"
        input_dir = collected_dir if collected_dir.exists() else raw_dir

    output_path = Path(args.output) if args.output else dataset.processed_path / "landmarks_videos.parquet"

    if args.frame_step < 1:
        raise ValueError("--frame-step debe ser mayor o igual a 1.")
    if not input_dir.exists():
        print(f"No existe directorio de videos para {dataset.name} en {input_dir}; se generara un archivo vacio.")

    detector = HandDetector(static_image_mode=False)
    try:
        video_paths = collect_video_paths(input_dir)
        samples = extract_from_video_paths(video_paths, detector, frame_step=args.frame_step)
    finally:
        detector.close()

    df = dataframe_from_samples(samples)
    save_features(df, output_path)
    if video_paths and df.empty:
        print("No se detectaron manos en los videos. Se genero un archivo vacio con columnas validas.")
    print(f"Videos procesados: {len(df)}")
    print(f"Archivo generado: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Ejecucion cancelada por el usuario.")
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
