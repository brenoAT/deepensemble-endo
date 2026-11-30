"""Consolidação da Tabela 2 — média dos 5 folds por modelo (Seção 2.5).

Corpo de `k-fold-ScrpitFinal.py` mantido: concatena os XLSX de folds, calcula
a média numérica por `modelo`, acrescenta a linha `fold = "mean"` e salva o
resultado. O original tinha o nome de saída hardcoded para EfficientNetB2;
aqui `--model`, `--folds-dir`, `--pattern` e `--output` são parâmetros.

PRÉ-REQUISITO: rodar `01_` e `03_` antes; os XLSX de fold não são versionados.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Consolida resultados k-fold por modelo.")
    parser.add_argument("--model", default=None, help="Filtra por nome do modelo (substring no arquivo ou coluna)")
    parser.add_argument("--folds-dir", default=".", help="Diretório onde estão os XLSX de folds")
    parser.add_argument("--pattern", default="Resultados_*_fold*.xlsx", help="Glob de arquivos de fold")
    parser.add_argument("--output", default="results/tabela2_kfold_top5.xlsx", help="Arquivo XLSX de saída")
    args = parser.parse_args(argv)

    folds_dir = Path(args.folds_dir)
    files = sorted(glob.glob(str(folds_dir / args.pattern)))
    if args.model:
        files = [f for f in files if args.model.lower() in Path(f).name.lower()]

    if not files:
        raise FileNotFoundError(f"Nenhum arquivo encontrado em {folds_dir / args.pattern} (model={args.model})")

    dfs = [pd.read_excel(f) for f in files]
    df_all = pd.concat(dfs, ignore_index=True)

    if args.model and "modelo" in df_all.columns:
        df_all = df_all[df_all["modelo"].astype(str).str.contains(args.model, case=False, na=False)]

    if "modelo" not in df_all.columns:
        raise ValueError("Coluna 'modelo' não encontrada nos arquivos de fold.")

    mean_df = df_all.groupby("modelo", as_index=False).mean(numeric_only=True)
    mean_df["fold"] = "mean"
    df_final = pd.concat([df_all, mean_df], ignore_index=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_excel(out, index=False)
    print(f"[OK] Consolidado {len(files)} arquivos -> {out}")
    print(df_final.to_string(index=False))


if __name__ == "__main__":
    main()
