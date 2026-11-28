"""Consolidação das Tabelas 1-3 do artigo.

Lê os arquivos de resultados gerados pelos wrappers anteriores e produz:
- `results/tabelas_consolidadas.xlsx` (planilha consolidada)
- Tabela Markdown no stdout para colar no README

Não treina nada.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_INPUTS = {
    "tabela1_holdout": "results/tabela1_holdout_11cnns.xlsx",
    "tabela2_kfold": "results/tabela2_kfold_top5.xlsx",
    "tabela3_ensembles": "results/tabela3_ensembles.xlsx",
}


def _read_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[AVISO] Arquivo não encontrado: {path}")
        return None
    try:
        return pd.read_excel(path)
    except Exception as e:
        print(f"[AVISO] Falha ao ler {path}: {e}")
        return None


def _to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        # fallback sem tabulate
        cols = list(df.columns)
        lines = ["| " + " | ".join(map(str, cols)) + " |"]
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Consolida e exibe Tabelas 1-3.")
    parser.add_argument("--tabela1", default=DEFAULT_INPUTS["tabela1_holdout"])
    parser.add_argument("--tabela2", default=DEFAULT_INPUTS["tabela2_kfold"])
    parser.add_argument("--tabela3", default=DEFAULT_INPUTS["tabela3_ensembles"])
    parser.add_argument("--output", default="results/tabelas_consolidadas.xlsx")
    args = parser.parse_args(argv)

    frames = {}
    for name, p in {
        "Tabela1_Holdout": Path(args.tabela1),
        "Tabela2_KFold": Path(args.tabela2),
        "Tabela3_Ensembles": Path(args.tabela3),
    }.items():
        df = _read_if_exists(p)
        if df is not None:
            frames[name] = df

    if not frames:
        print("[AVISO] Nenhuma tabela encontrada para consolidar.")
        return

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for sheet, df in frames.items():
            df.to_excel(writer, sheet_name=sheet[:31], index=False)

    print(f"[OK] Planilha consolidada salva em: {out}\n")
    for name, df in frames.items():
        print(f"## {name}")
        print(_to_markdown(df))
        print()


if __name__ == "__main__":
    main()
