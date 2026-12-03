"""Eq. 4 — grid search de pesos (Seção 2.4.3).

Busca exaustiva em [0,1]^4 com passo 0.05, Σw=1 e w5 = 1 - soma,
maximizando F1 do weighted soft voting sobre as probabilidades de teste
por fold.

Referência: script original da pesquisa (`Grid - Mlehores pesos.py`, não versionado).
Saídas:
- `probs/weights_optimized.json`
- `results/grid_search_weights.csv`
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


DEFAULT_MODELS = [
    "DenseNet121",
    "ResNet50",
    "InceptionV3",
    "MobileNetV2",
    "EfficientNetB2",
]


def _load_fold_probs(probs_dir: Path, models: list[str], n_folds: int = 5) -> dict[str, np.ndarray]:
    probs = {}
    for model in models:
        fold_probs = []
        for k in range(n_folds):
            p = probs_dir / f"{model}_fold{k}_test70_probs.npy"
            if not p.exists():
                raise FileNotFoundError(f"Probabilidade não encontrada: {p}")
            fold_probs.append(np.load(p).astype(np.float64).reshape(-1))
        probs[model] = np.mean(np.stack(fold_probs, axis=0), axis=0)
    return probs


def _load_y_true(probs_dir: Path) -> np.ndarray:
    p = probs_dir / "y_test-folds.npy"
    if not p.exists():
        raise FileNotFoundError(f"Arquivo de labels não encontrado: {p}")
    return np.load(p).astype(int).reshape(-1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Eq. 4 - Grid search de pesos do ensemble.")
    parser.add_argument("--probs-dir", default="probs")
    parser.add_argument("--output-json", default="probs/weights_optimized.json")
    parser.add_argument("--output-csv", default="results/grid_search_weights.csv")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args(argv)

    probs_dir = Path(args.probs_dir)
    y_true = _load_y_true(probs_dir)
    probs = _load_fold_probs(probs_dir, DEFAULT_MODELS, n_folds=args.n_folds)
    p_stack = np.stack([probs[m] for m in DEFAULT_MODELS], axis=0)  # (5, N)

    # grid in [0,1]^4, w5 = 1 - sum
    steps = np.round(np.arange(0.0, 1.0 + 1e-9, args.step), 10)
    best = None
    history = []

    for w1, w2, w3, w4 in product(steps, repeat=4):
        w5 = round(1.0 - (w1 + w2 + w3 + w4), 10)
        if w5 < -1e-9 or w5 > 1.0 + 1e-9:
            continue
        w5 = min(max(w5, 0.0), 1.0)
        w = np.array([w1, w2, w3, w4, w5], dtype=np.float64)
        if abs(w.sum() - 1.0) > 1e-8:
            continue
        score = (w[:, None] * p_stack).sum(axis=0)
        pred = (score >= args.threshold).astype(int)
        acc = float(accuracy_score(y_true, pred))
        f1 = float(f1_score(y_true, pred, zero_division=0))
        row = {
            "w_DenseNet121": w1,
            "w_ResNet50": w2,
            "w_InceptionV3": w3,
            "w_MobileNetV2": w4,
            "w_EfficientNetB2": w5,
            "accuracy": acc,
            "f1": f1,
        }
        history.append(row)
        if best is None or f1 > best["f1"] or (f1 == best["f1"] and acc > best["accuracy"]):
            best = row.copy()

    if best is None:
        raise RuntimeError("Nenhuma combinação válida de pesos encontrada.")

    hist_df = pd.DataFrame(history).sort_values(["f1", "accuracy"], ascending=False).reset_index(drop=True)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    hist_df.to_csv(out_csv, index=False)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": DEFAULT_MODELS,
        "step": args.step,
        "threshold": args.threshold,
        "objective": "max_f1",
        "weights": {m: float(best[f"w_{m}"]) for m in DEFAULT_MODELS},
        "metrics": {"accuracy": float(best["accuracy"]), "f1": float(best["f1"])},
        "combinations_evaluated": len(history),
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Combinações avaliadas: {len(history)}")
    print(f"[OK] Melhor F1: {best['f1']:.6f} | Acc: {best['accuracy']:.6f}")
    print(f"[OK] Pesos: {payload['weights']}")
    print(f"[OK] Salvo: {out_json}")
    print(f"[OK] Salvo: {out_csv}")


if __name__ == "__main__":
    main()
