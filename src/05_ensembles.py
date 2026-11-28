"""Tabela 3 — Eqs. 1, 2, 3 (Seção 2.4).

Implementa Majority Voting (Eq. 1), Soft Voting (Eq. 2) e Weighted Soft
Voting (Eq. 3) a partir das probabilidades salvas em `probs/`.

Referência: blocos finais ativos de
`src/legacy/archive/Ensemble-Hard voting.py`,
`src/legacy/archive/Ensemble-Soft voting.py` e
`src/legacy/archive/Ensemble-Weighted soft voting.py`.

Sanity check: se acc/F1 do weighted_soft divergirem > 0.005 dos valores
reportados no artigo (acc=0.9663, f1=0.9725), apenas imprime AVISO.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_MODELS = [
    "DenseNet121",
    "ResNet50",
    "InceptionV3",
    "MobileNetV2",
    "EfficientNetB2",
]
DEFAULT_WEIGHTS = {
    "DenseNet121": 0.20,
    "ResNet50": 0.20,
    "InceptionV3": 0.20,
    "MobileNetV2": 0.20,
    "EfficientNetB2": 0.20,
}
ARTICLE_ACC = 0.9663
ARTICLE_F1 = 0.9725
SANITY_TOL = 0.005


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


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    try:
        out["auc_roc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        out["auc_roc"] = float("nan")
    try:
        out["auc_pr"] = float(average_precision_score(y_true, y_score))
    except Exception:
        out["auc_pr"] = float("nan")
    return out


def _load_weights(weights_path: Path, models: list[str]) -> dict[str, float]:
    if weights_path.exists():
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        w = data.get("weights", data)
        weights = {m: float(w[m]) for m in models if m in w}
        if len(weights) != len(models):
            missing = [m for m in models if m not in weights]
            raise ValueError(f"Pesos ausentes para modelos: {missing}")
        return weights
    return {m: DEFAULT_WEIGHTS[m] for m in models}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tabela 3 - Ensembles (Eqs. 1-3).")
    parser.add_argument("--probs-dir", default="probs", help="Diretório com .npy")
    parser.add_argument("--weights-file", default="probs/weights_optimized.json", help="JSON com pesos otimizados")
    parser.add_argument("--output", default="results/tabela3_ensembles.xlsx", help="XLSX de saída")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args(argv)

    probs_dir = Path(args.probs_dir)
    y_true = _load_y_true(probs_dir)
    probs = _load_fold_probs(probs_dir, DEFAULT_MODELS, n_folds=args.n_folds)

    # Eq. 1 - Majority/Hard Voting
    binary = np.stack([(probs[m] >= args.threshold).astype(int) for m in DEFAULT_MODELS], axis=1)
    hard_pred = (np.sum(binary, axis=1) >= (len(DEFAULT_MODELS) / 2)).astype(int)
    hard_score = np.mean(np.stack([probs[m] for m in DEFAULT_MODELS], axis=0), axis=0)

    # Eq. 2 - Soft Voting
    soft_score = hard_score
    soft_pred = (soft_score >= args.threshold).astype(int)

    # Eq. 3 - Weighted Soft Voting
    weights = _load_weights(Path(args.weights_file), DEFAULT_MODELS)
    denom = sum(weights.values())
    if denom == 0:
        raise ValueError("Soma dos pesos não pode ser zero.")
    weighted_score = sum(weights[m] * probs[m] for m in DEFAULT_MODELS) / denom
    weighted_pred = (weighted_score >= args.threshold).astype(int)

    rows = []
    for name, pred, score in [
        ("majority_voting", hard_pred, hard_score),
        ("soft_voting", soft_pred, soft_score),
        ("weighted_soft_voting", weighted_pred, weighted_score),
    ]:
        row = {"ensemble": name, **_metrics(y_true, pred, score)}
        rows.append(row)

    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out, index=False)

    wrow = df[df["ensemble"] == "weighted_soft_voting"].iloc[0]
    acc, f1 = float(wrow["accuracy"]), float(wrow["f1"])
    print(df.to_string(index=False))
    print(f"\n[OK] Salvo: {out}")
    print(f"[INFO] Pesos usados: {weights}")
    if abs(acc - ARTICLE_ACC) > SANITY_TOL or abs(f1 - ARTICLE_F1) > SANITY_TOL:
        print(
            f"[AVISO] Sanity check fora da tolerância ±{SANITY_TOL}: "
            f"weighted_soft acc={acc:.4f} (ref {ARTICLE_ACC:.4f}), f1={f1:.4f} (ref {ARTICLE_F1:.4f}). "
            "Nenhum ajuste automático foi aplicado."
        )
    else:
        print(
            f"[OK] Sanity check dentro da tolerância ±{SANITY_TOL}: "
            f"acc={acc:.4f}, f1={f1:.4f}."
        )


if __name__ == "__main__":
    main()
