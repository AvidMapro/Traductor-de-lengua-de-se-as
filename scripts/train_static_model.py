from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from app.feature_extractor import FEATURE_COLUMNS
from app.dataset_registry import DatasetConfig, ensure_static_training, get_dataset, warn_if_not_supported


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entrena un modelo estatico basado en landmarks.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", default=None, help="CSV o Parquet con landmarks procesados.")
    parser.add_argument("--model-choice", choices=["random_forest", "svm", "mlp"], default="random_forest")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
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


def load_training_dataframe(dataset: DatasetConfig, input_arg: str | None) -> tuple[pd.DataFrame, list[Path]]:
    if input_arg:
        input_path = Path(input_arg)
        if not input_path.exists():
            raise FileNotFoundError(f"No existe el archivo procesado: {input_path}")
        return load_dataframe(input_path), [input_path]

    existing_paths = [path for path in default_input_paths(dataset) if path.exists()]
    if not existing_paths:
        raise FileNotFoundError(
            f"No se encontraron landmarks procesados para '{dataset.name}'. "
            f"Ejecuta: .\\launcher.ps1 preprocess --dataset {dataset.name}"
        )

    frames = [load_dataframe(path) for path in existing_paths]
    return pd.concat(frames, ignore_index=True), existing_paths


def build_model(model_choice: str):
    if model_choice == "svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(probability=True, kernel="rbf", C=3.0, gamma="scale")),
            ]
        )
    if model_choice == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)),
            ]
        )
    return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)


def main() -> None:
    args = build_parser().parse_args()
    dataset = get_dataset(args.dataset)
    warning = warn_if_not_supported(dataset)
    if warning:
        print(warning)
    ensure_static_training(dataset, "static")

    df, input_paths = load_training_dataframe(dataset, args.input)
    if df.empty:
        raise ValueError(
            "El dataset procesado esta vacio. Si es ASL, ejecuta download-asl y preprocess. "
            "Si es LSEC, primero recolecta muestras reales con collect."
        )
    missing_columns = [column for column in FEATURE_COLUMNS + ["label"] if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Faltan columnas requeridas en el dataset procesado: {missing_columns}")
    if df["label"].nunique() < 2:
        raise ValueError("Se necesitan al menos 2 clases distintas para entrenar un clasificador.")
    class_counts = df["label"].value_counts()
    if class_counts.min() < 2:
        raise ValueError("Cada clase debe tener al menos 2 muestras detectadas para entrenar y evaluar.")

    X = df[FEATURE_COLUMNS]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["label"])
    stratify = y
    min_test_size = df["label"].nunique() / len(df)
    test_size = max(args.test_size, min_test_size)
    if test_size >= 0.5:
        test_size = 0.5

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    model = build_model(args.model_choice)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    model_dir = MODELS_DIR / dataset.name / "static"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    joblib.dump(label_encoder, model_dir / "label_encoder.joblib")

    metadata = {
        "dataset": dataset.name,
        "mode": "static",
        "model_choice": args.model_choice,
        "input_files": [path.relative_to(PROJECT_ROOT).as_posix() for path in input_paths],
        "num_samples": int(len(df)),
        "num_classes": int(df["label"].nunique()),
        "accuracy": float(accuracy),
        "labels": label_encoder.classes_.tolist(),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{dataset.name}_static_train_metrics.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Ejecucion cancelada por el usuario.")
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
