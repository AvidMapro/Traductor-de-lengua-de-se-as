from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_DIRS = [
    "app",
    "scripts",
    "datasets",
    "datasets/asl",
    "datasets/asl/raw",
    "datasets/asl/processed",
    "datasets/sign_language_mnist",
    "datasets/sign_language_mnist/raw",
    "datasets/sign_language_mnist/processed",
    "datasets/lsa64",
    "datasets/lsa64/raw",
    "datasets/lsa64/processed",
    "datasets/wlasl",
    "datasets/wlasl/raw",
    "datasets/wlasl/processed",
    "datasets/lsec",
    "datasets/lsec/raw",
    "datasets/lsec/collected",
    "datasets/lsec/processed",
    "models",
    "reports",
]
REQUIRED_MODULES = [
    "cv2",
    "mediapipe",
    "numpy",
    "pandas",
    "sklearn",
    "joblib",
    "pyarrow",
    "kaggle",
]
APP_MODULES = [
    "app.camera",
    "app.dataset_registry",
    "app.hand_detector",
    "app.feature_extractor",
    "app.predictor",
    "app.text_builder",
    "app.main",
]


def check_dirs() -> list[str]:
    missing = []
    for relative_dir in REQUIRED_DIRS:
        path = PROJECT_ROOT / relative_dir
        if not path.exists() or not path.is_dir():
            missing.append(relative_dir)
    return missing


def check_imports(module_names: list[str]) -> dict[str, str]:
    failures: dict[str, str] = {}
    for module_name in module_names:
        try:
            if module_name == "kaggle":
                if importlib.util.find_spec(module_name) is None:
                    raise ImportError("No module named 'kaggle'")
                continue
            importlib.import_module(module_name)
        except Exception as exc:
            failures[module_name] = str(exc)
    return failures


def kaggle_credentials_status() -> str:
    env_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if env_token:
        return "ok: KAGGLE_API_TOKEN disponible"

    access_token = Path.home() / ".kaggle" / "access_token"
    if access_token.exists() and access_token.read_text(encoding="utf-8").strip():
        return "ok: %USERPROFILE%\\.kaggle\\access_token encontrado"

    env_user = os.getenv("KAGGLE_USERNAME")
    env_key = os.getenv("KAGGLE_KEY")
    if env_user and env_key:
        return "ok: variables KAGGLE_USERNAME/KAGGLE_KEY legacy disponibles"

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        return (
            "warning: falta Kaggle API. Usa KAGGLE_API_TOKEN o "
            "%USERPROFILE%\\.kaggle\\access_token. kaggle.json solo es fallback legacy."
        )

    try:
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "warning: %USERPROFILE%\\.kaggle\\kaggle.json existe, pero no es JSON valido."

    if data.get("username") and data.get("key"):
        return "ok: kaggle.json legacy encontrado"
    return "warning: kaggle.json no contiene username/key."


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Proyecto: {PROJECT_ROOT}")

    missing_dirs = check_dirs()
    dependency_failures = check_imports(REQUIRED_MODULES)
    app_failures = check_imports(APP_MODULES)
    kaggle_status = kaggle_credentials_status()

    if missing_dirs:
        print("Carpetas faltantes:")
        for item in missing_dirs:
            print(f"  - {item}")
    else:
        print("Carpetas: ok")

    if dependency_failures:
        print("Dependencias faltantes o rotas:")
        for module_name, error in dependency_failures.items():
            print(f"  - {module_name}: {error}")
        print("Ejecuta: .\\launcher.ps1 setup")
    else:
        print("Dependencias principales: ok")

    if app_failures:
        print("Imports internos fallidos:")
        for module_name, error in app_failures.items():
            print(f"  - {module_name}: {error}")
    else:
        print("Imports internos: ok")

    print(f"Kaggle: {kaggle_status}")

    if missing_dirs or dependency_failures or app_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
