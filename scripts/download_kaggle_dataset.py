from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
import os

import requests

from app.dataset_registry import get_dataset, warn_if_not_supported


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
KAGGLE_DIR = Path.home() / ".kaggle"
ACCESS_TOKEN_PATH = KAGGLE_DIR / "access_token"
KAGGLE_JSON_PATH = KAGGLE_DIR / "kaggle.json"


@dataclass(frozen=True)
class AuthConfig:
    method: str
    token: str | None = None


def kaggle_auth_instructions() -> str:
    return (
        "No se encontro autenticacion de Kaggle.\n"
        "Configura una de estas opciones:\n"
        "  1. Variable de entorno: $env:KAGGLE_API_TOKEN=\"KGAT_...\"\n"
        "  2. Archivo: %USERPROFILE%\\.kaggle\\access_token con el token KGAT_...\n"
        "  3. Compatibilidad antigua: %USERPROFILE%\\.kaggle\\kaggle.json si ya lo tienes."
    )


def read_access_token_file() -> str | None:
    if not ACCESS_TOKEN_PATH.exists():
        return None
    token = ACCESS_TOKEN_PATH.read_text(encoding="utf-8").strip()
    return token or None


def detect_auth() -> AuthConfig:
    env_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if env_token:
        return AuthConfig(method="api_token_env", token=env_token)

    file_token = read_access_token_file()
    if file_token:
        return AuthConfig(method="api_token_file", token=file_token)

    if KAGGLE_JSON_PATH.exists():
        return AuthConfig(method="kaggle_json")

    raise SystemExit(kaggle_auth_instructions())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Descarga datasets soportados desde Kaggle.")
    parser.add_argument("--dataset", default="asl_alphabet", help="Dataset registrado a descargar.")
    parser.add_argument("--slug", default="grassknoted/asl-alphabet", help="Slug del dataset de Kaggle.")
    parser.add_argument("--force", action="store_true", help="Elimina la descarga previa antes de volver a descargar.")
    return parser


def validate_slug(slug: str) -> None:
    parts = slug.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("El slug debe tener el formato owner/dataset, por ejemplo grassknoted/asl-alphabet.")


def unzip_dataset(zip_path: Path, target_dir: Path) -> None:
    try:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(target_dir)
    except zipfile.BadZipFile as exc:
        raise RuntimeError("Kaggle no devolvio un archivo ZIP valido. Revisa el token y permisos del dataset.") from exc
    finally:
        if zip_path.exists():
            zip_path.unlink()


def download_with_api_token(slug: str, target_dir: Path, token: str) -> None:
    validate_slug(slug)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    zip_path = target_dir / f"{slug.replace('/', '_')}.zip"
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "sign-translator/1.0",
    }

    with requests.get(url, headers=headers, stream=True, timeout=60) as response:
        if response.status_code in {401, 403}:
            raise RuntimeError(
                "Kaggle rechazo el API Token. Verifica que KAGGLE_API_TOKEN o access_token sean correctos."
            )
        if response.status_code == 404:
            raise RuntimeError(f"No se encontro el dataset '{slug}' en Kaggle.")
        if not response.ok:
            body = response.text[:500]
            raise RuntimeError(f"Kaggle respondio HTTP {response.status_code}: {body}")

        with zip_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    unzip_dataset(zip_path, target_dir)


def download_with_kaggle_json(slug: str, target_dir: Path) -> None:
    try:
        data = json.loads(KAGGLE_JSON_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("%USERPROFILE%\\.kaggle\\kaggle.json existe, pero no es JSON valido.") from exc

    if not data.get("username") or not data.get("key"):
        raise RuntimeError("kaggle.json existe, pero no contiene username/key.")

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError("No se encontro el paquete 'kaggle'. Ejecuta: .\\launcher.ps1 setup") from exc
    except OSError as exc:
        raise RuntimeError("No se pudo inicializar Kaggle con kaggle.json.") from exc

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(target_dir), unzip=True, quiet=False)


def main() -> None:
    args = build_parser().parse_args()
    dataset = get_dataset(args.dataset)
    warning = warn_if_not_supported(dataset)
    if warning:
        print(warning)
    if dataset.downloader != "kaggle":
        raise SystemExit(
            f"'{dataset.name}' no tiene downloader implementado. "
            f"Fuente registrada: {dataset.source}"
        )

    slug = args.slug
    if dataset.name == "asl_alphabet" and args.slug == "grassknoted/asl-alphabet":
        slug = "grassknoted/asl-alphabet"
    validate_slug(slug)

    target_dir = dataset.raw_path
    if args.force and target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        auth = detect_auth()
        if auth.method in {"api_token_env", "api_token_file"}:
            assert auth.token is not None
            download_with_api_token(slug, target_dir, auth.token)
        else:
            download_with_kaggle_json(slug, target_dir)
    except Exception as exc:
        raise SystemExit(f"No se pudo descargar el dataset '{slug}' desde Kaggle: {exc}") from exc

    print(f"Dataset descargado en: {target_dir}")


if __name__ == "__main__":
    main()
