"""Tabela 2 — StratifiedKFold k=5, top-5, 224×224.

Wrapper fino para `src/legacy/archive/Código-k-fold.py`.
O script legado salva pesos por fold, probabilidades por fold no conjunto
de teste e o arquivo `probs/y_test-folds.npy`.
"""

from __future__ import annotations

import argparse
import os
import runpy
from pathlib import Path


LEGACY_PATH = Path(__file__).resolve().parent / "legacy" / "archive" / "Código-k-fold.py"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tabela 2 - StratifiedKFold k=5, top-5, 224x224.")
    parser.add_argument("--k", type=int, default=5, help="Número de folds (legado original: 5)")
    parser.add_argument("--img-size", type=int, default=224, help="Tamanho da imagem (legado original: 224)")
    args = parser.parse_args(argv)

    if args.k != 5:
        print(f"[AVISO] Legado original está configurado para k=5; --k={args.k} pode exigir ajuste no legado.")
    if args.img_size != 224:
        print(f"[AVISO] Legado original usa 224x224; --img-size={args.img_size} pode exigir ajuste no legado.")

    os.environ["DEEPENSEMBLE_K_FOLDS"] = str(args.k)
    os.environ["DEEPENSEMBLE_IMG_SIZE"] = str(args.img_size)

    print(f"[INFO] Executando legado: {LEGACY_PATH}")
    runpy.run_path(str(LEGACY_PATH), run_name="__main__")


if __name__ == "__main__":
    main()
