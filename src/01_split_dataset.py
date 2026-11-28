"""Preparação de dados (80/10/10 em pastas). Base para o
hold-out 80/20 do artigo — ver Notas de Reprodução no README.

Wrapper fino: importa a lógica de `src/legacy/archive/Separar_Dataset.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


LEGACY_PATH = Path(__file__).resolve().parent / "legacy" / "archive" / "Separar_Dataset.py"


def _load_legacy():
    spec = importlib.util.spec_from_file_location("legacy_separar_dataset", LEGACY_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {LEGACY_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Split dataset em train/val/test (80/10/10).")
    parser.add_argument("--source", required=True, help="Diretório fonte com subpastas por classe")
    parser.add_argument("--dest", required=True, help="Diretório destino do split")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    parser.add_argument("--train-size", type=float, default=0.8)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    args = parser.parse_args(argv)

    legacy = _load_legacy()
    legacy.split_dataset_by_folders(
        source_dir=args.source,
        output_dir=args.dest,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
