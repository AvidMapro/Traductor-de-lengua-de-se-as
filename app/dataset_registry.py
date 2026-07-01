from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    display_name: str
    language: str
    dataset_type: str
    source: str
    raw_dir: str
    processed_dir: str
    recommended_training_mode: str
    status: str
    downloader: str | None = None
    notes: str = ""
    label_values: tuple[str, ...] = ()

    @property
    def raw_path(self) -> Path:
        return PROJECT_ROOT / self.raw_dir

    @property
    def processed_path(self) -> Path:
        return PROJECT_ROOT / self.processed_dir

    @property
    def is_image_dataset(self) -> bool:
        return self.dataset_type in {"image_static", "landmarks_static"}

    @property
    def is_video_dataset(self) -> bool:
        return self.dataset_type in {"video_dynamic", "landmarks_dynamic"}


DATASETS: dict[str, DatasetConfig] = {
    "asl_alphabet": DatasetConfig(
        name="asl_alphabet",
        display_name="ASL Alphabet",
        language="American Sign Language (ASL)",
        dataset_type="image_static",
        source="Kaggle: grassknoted/asl-alphabet",
        raw_dir="datasets/asl/raw",
        processed_dir="datasets/asl/processed",
        recommended_training_mode="static",
        status="supported",
        downloader="kaggle",
        notes="MVP principal funcional para reconocimiento estatico por imagenes.",
        label_values=(
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
            "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "del", "nothing", "space",
        ),
    ),
    "sign_language_mnist": DatasetConfig(
        name="sign_language_mnist",
        display_name="Sign Language MNIST",
        language="American Sign Language (ASL)",
        dataset_type="image_static",
        source="Kaggle: datamunge/sign-language-mnist",
        raw_dir="datasets/sign_language_mnist/raw",
        processed_dir="datasets/sign_language_mnist/processed",
        recommended_training_mode="static",
        status="experimental",
        downloader=None,
        notes="Preparado para futuro; requiere parser de CSV/pixeles antes de entrenar.",
        label_values=tuple(),
    ),
    "lsa64": DatasetConfig(
        name="lsa64",
        display_name="LSA64",
        language="Lengua de Senas Argentina (LSA)",
        dataset_type="video_dynamic",
        source="LSA64 dataset",
        raw_dir="datasets/lsa64/raw",
        processed_dir="datasets/lsa64/processed",
        recommended_training_mode="dynamic",
        status="experimental",
        downloader=None,
        notes="Dataset dinamico de videos; no debe pasar por el pipeline estatico de imagenes.",
        label_values=tuple(),
    ),
    "wlasl": DatasetConfig(
        name="wlasl",
        display_name="WLASL",
        language="American Sign Language (ASL)",
        dataset_type="video_dynamic",
        source="WLASL dataset",
        raw_dir="datasets/wlasl/raw",
        processed_dir="datasets/wlasl/processed",
        recommended_training_mode="dynamic",
        status="experimental",
        downloader=None,
        notes="Dataset dinamico de palabras ASL; requiere pipeline temporal antes de entrenar.",
        label_values=tuple(),
    ),
    "lsec_custom": DatasetConfig(
        name="lsec_custom",
        display_name="LSEC Custom",
        language="Lengua de Senas Ecuatoriana (LSEC)",
        dataset_type="image_static",
        source="Dataset propio basado en recoleccion local y referencias curadas",
        raw_dir="datasets/lsec/raw",
        processed_dir="datasets/lsec/processed",
        recommended_training_mode="static",
        status="future",
        downloader=None,
        notes="Fase futura; ASL, LSA y WLASL no equivalen a LSEC.",
        label_values=tuple(),
    ),
}

ALIASES: dict[str, str] = {
    "asl": "asl_alphabet",
    "lsec": "lsec_custom",
}


def canonical_dataset_name(name: str) -> str:
    normalized = name.strip().lower()
    return ALIASES.get(normalized, normalized)


def get_dataset(name: str) -> DatasetConfig:
    canonical = canonical_dataset_name(name)
    try:
        return DATASETS[canonical]
    except KeyError as exc:
        valid = ", ".join(sorted(DATASETS | ALIASES))
        raise ValueError(f"Dataset no soportado: {name}. Opciones validas: {valid}") from exc


def list_datasets() -> list[DatasetConfig]:
    return list(DATASETS.values())


def warn_if_not_supported(dataset: DatasetConfig) -> str | None:
    if dataset.status == "supported":
        return None
    return f"Advertencia: '{dataset.name}' esta en estado {dataset.status}; el soporte aun no es completo."


def ensure_static_image_pipeline(dataset: DatasetConfig) -> None:
    if dataset.is_video_dataset:
        raise ValueError(
            f"'{dataset.name}' es un dataset de video ({dataset.dataset_type}). "
            "El pipeline de imagenes estaticas no aplica todavia."
        )
    if dataset.dataset_type == "landmarks_static":
        raise ValueError(
            f"'{dataset.name}' ya esta definido como landmarks_static; agrega un parser especifico antes de preprocesar imagenes."
        )


def ensure_static_training(dataset: DatasetConfig, mode: str) -> None:
    if mode != "static":
        raise ValueError(f"Por ahora solo se soporta entrenamiento static. '{dataset.name}' recomienda {dataset.recommended_training_mode}.")
    if dataset.recommended_training_mode != "static":
        raise ValueError(
            f"'{dataset.name}' recomienda entrenamiento {dataset.recommended_training_mode}; "
            "el entrenamiento static actual no aplica."
        )
