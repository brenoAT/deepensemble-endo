"""Preparação de dados: split 80/10/10 em pastas — Seção 2.1 / base das
Tabelas 1-3 do artigo (hold-out 80/20 reportado = val/ + test/).

Corpo copiado do script original da pesquisa (`Separar_Dataset.py`, não
versionado) sem alteração de algoritmo: apenas o bloco final com caminhos
hardcoded virou argparse e os caminhos passaram a ser relativos ao repositório.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

from configs.experiment_config import DATASET_DIR, DATASET_SPLIT_DIR, SEED


def split_dataset_by_folders(
    source_dir,
    output_dir,
    train_size=0.8,
    val_size=0.1,
    test_size=0.1,
    seed=42
):
    random.seed(seed)

    classes = os.listdir(source_dir)

    for class_name in classes:
        class_path = os.path.join(source_dir, class_name)

        if not os.path.isdir(class_path):
            continue

        images = [
            os.path.join(class_path, f)
            for f in os.listdir(class_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

        random.shuffle(images)

        total = len(images)
        train_end = int(train_size * total)
        val_end = train_end + int(val_size * total)

        splits = {
            'train': images[:train_end],
            'val': images[train_end:val_end],
            'test': images[val_end:]
        }

        for split, imgs in splits.items():
            split_class_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(split_class_dir, exist_ok=True)

            for img_path in imgs:
                filename = os.path.basename(img_path)
                dst = os.path.join(split_class_dir, filename)
                shutil.copy(img_path, dst)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Split 80/10/10 em train/val/test (Seção 2.1; base do hold-out 80/20)."
    )
    parser.add_argument(
        "--source",
        default=str(DATASET_DIR),
        help="Diretório fonte com subpastas por classe (padrão: Dataset/)",
    )
    parser.add_argument(
        "--dest",
        default=str(DATASET_SPLIT_DIR),
        help="Diretório destino do split (padrão: Dataset_Split/)",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Semente aleatória (original: 42)")
    parser.add_argument("--train-size", type=float, default=0.8)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    args = parser.parse_args(argv)

    split_dataset_by_folders(
        source_dir=args.source,
        output_dir=args.dest,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    print("✅ Dataset separado por classe em treino, validação e teste!")


if __name__ == "__main__":
    main()
