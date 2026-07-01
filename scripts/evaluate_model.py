from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from app.feature_extractor import FEATURE_COLUMNS
from app.dataset_registry import DatasetConfig, ensure_static_training, get_dataset, warn_if_not_supported


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evalua un modelo estatico entrenado.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", default=None, help="CSV o Parquet con landmarks procesados.")
    return parser


def load_dataframe(input_path: Path) -> pd.DataFrame:
    if input_path.suffix.lower() == ".csv":
        return pd.read_csv(input_path)
    return pd.read_parquet(input_path)


def default_input_paths(dataset: DatasetConfig) -> list[Path]:
    processed_dir = dataset.processed_path
    return [
        processed_dir / "landmarks_images.parquet",
        processed_dir / "landmarks_videos.parquet",
        processed_dir / "landmarks_images.csv",
        processed_dir / "landmarks_videos.csv",
    ]


def load_evaluation_dataframe(dataset: DatasetConfig, input_arg: str | None) -> pd.DataFrame:
    if input_arg:
        input_path = Path(input_arg)
        if not input_path.exists():
            raise FileNotFoundError(f"No existe el archivo procesado: {input_path}")
        return load_dataframe(input_path)

    existing_paths = [path for path in default_input_paths(dataset) if path.exists()]
    if not existing_paths:
        raise FileNotFoundError(
            f"No se encontraron landmarks procesados para '{dataset.name}'. "
            f"Ejecuta: .\\launcher.ps1 preprocess --dataset {dataset.name}"
        )
    return pd.concat([load_dataframe(path) for path in existing_paths], ignore_index=True)


def main() -> None:
    args = build_parser().parse_args()
    dataset = get_dataset(args.dataset)
    warning = warn_if_not_supported(dataset)
    if warning:
        print(warning)
    ensure_static_training(dataset, "static")

    model_dir = MODELS_DIR / dataset.name / "static"
    model_path = model_dir / "model.joblib"
    encoder_path = model_dir / "label_encoder.joblib"
    if not model_path.exists() or not encoder_path.exists():
        raise FileNotFoundError(
            f"No existe un modelo entrenado para '{dataset.name}'. "
            f"Ejecuta: .\\launcher.ps1 train --dataset {dataset.name} --mode static"
        )

    model = joblib.load(model_dir / "model.joblib")
    label_encoder = joblib.load(model_dir / "label_encoder.joblib")
    df = load_evaluation_dataframe(dataset, args.input)
    if df.empty:
        raise ValueError("El dataset procesado esta vacio; no hay muestras para evaluar.")
    missing_columns = [column for column in FEATURE_COLUMNS + ["label"] if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Faltan columnas requeridas en el dataset procesado: {missing_columns}")

    X = df[FEATURE_COLUMNS]
    y_true = label_encoder.transform(df["label"])
    y_pred = model.predict(X)
    report = classification_report(y_true, y_pred, target_names=label_encoder.classes_, output_dict=True, zero_division=0)
    result = {
        "dataset": dataset.name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": report,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"{dataset.name}_static_evaluation.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Ejecucion cancelada por el usuario.")
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
