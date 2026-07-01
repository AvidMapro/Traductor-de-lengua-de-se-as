from __future__ import annotations

import argparse

from app.dataset_registry import get_dataset, list_datasets, warn_if_not_supported


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Consulta el registro de datasets soportados.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="Lista datasets registrados.")
    info_parser = subparsers.add_parser("info", help="Muestra detalle de un dataset.")
    info_parser.add_argument("--dataset", required=True)
    return parser


def print_dataset_row() -> None:
    print(f"{'name':<22} {'type':<18} {'status':<13} {'recommended':<12} language")
    print("-" * 90)
    for dataset in list_datasets():
        print(
            f"{dataset.name:<22} {dataset.dataset_type:<18} "
            f"{dataset.status:<13} {dataset.recommended_training_mode:<12} {dataset.language}"
        )


def print_dataset_info(name: str) -> None:
    dataset = get_dataset(name)
    warning = warn_if_not_supported(dataset)
    if warning:
        print(warning)
    print(f"Nombre interno: {dataset.name}")
    print(f"Nombre visible: {dataset.display_name}")
    print(f"Lengua: {dataset.language}")
    print(f"Tipo: {dataset.dataset_type}")
    print(f"Fuente: {dataset.source}")
    print(f"Raw: {dataset.raw_dir}")
    print(f"Processed: {dataset.processed_dir}")
    print(f"Entrenamiento recomendado: {dataset.recommended_training_mode}")
    print(f"Estado: {dataset.status}")
    print(f"Downloader: {dataset.downloader or 'no implementado'}")
    if dataset.notes:
        print(f"Notas: {dataset.notes}")


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "list":
        print_dataset_row()
    elif args.command == "info":
        print_dataset_info(args.dataset)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
