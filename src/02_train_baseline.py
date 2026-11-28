"""Tabela 1 — hold-out 80/20 com 11 CNNs, 224×224.

Wrapper fino para o script legado
`src/legacy/archive/Código_inicial-modificado(explicação).py`, que possui
checkpoint por `val_loss` e exportação de Excel por modelo. O
`Codigo_Inicial.py` não é usado por não salvar Excel.

Observação: o script legado original é executável como script monolítico.
Este wrapper expõe CLI e executa o legado em processo isolado via runpy,
permitindo sobrescrever argumentos por variáveis de ambiente/CLI quando
possível. Para reprodução fiel, revise caminhos internos do legado.
"""

from __future__ import annotations

import argparse
import os
import runpy
from pathlib import Path


LEGACY_PATH = (
    Path(__file__).resolve().parent
    / "legacy"
    / "archive"
    / "Código_inicial-modificado(explicação).py"
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tabela 1 - hold-out 80/20 com 11 CNNs, 224x224.")
    parser.add_argument("--dataset-dir", default=None, help="Diretório base do Dataset_Split")
    parser.add_argument("--epochs", type=int, default=None, help="Número de épocas (se suportado pelo legado)")
    parser.add_argument("--img-size", type=int, default=224, help="Tamanho da imagem (legado original usa 224)")
    parser.add_argument(
        "--output",
        default="results/tabela1_holdout_11cnns.xlsx",
        help="Caminho alvo para consolidar/renomear saída (pós-processamento manual pode ser necessário)",
    )
    args = parser.parse_args(argv)

    if args.img_size != 224:
        print(f"[AVISO] Legado original usa 224x224; img-size={args.img_size} pode não ser aplicado sem edição do legado.")
    if args.dataset_dir:
        os.environ["DEEPENSEMBLE_DATASET_DIR"] = args.dataset_dir
    if args.epochs is not None:
        os.environ["DEEPENSEMBLE_EPOCHS"] = str(args.epochs)
    os.environ["DEEPENSEMBLE_OUTPUT_TABLE1"] = args.output

    print(f"[INFO] Executando legado: {LEGACY_PATH}")
    print("[INFO] Saída esperada (legado): Dataset-endoscopy-{{nome}}.xlsx; renomear/consolidar para:", args.output)
    runpy.run_path(str(LEGACY_PATH), run_name="__main__")


if __name__ == "__main__":
    main()
