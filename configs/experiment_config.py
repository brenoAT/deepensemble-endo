"""Configuração central do experimento DeepEnsemble-Endo.

Artigo: Artefactum v25i112.002 - "Ensembles de Deep Learning no
Diagnóstico de Lesões Endoscópicas".
"""

from __future__ import annotations

from pathlib import Path

# Reprodutibilidade / protocolo
SEED = 42
IMG_SIZE = 224
# Épocas padrão dos scripts de treino (02 e 03, respectivamente).
EPOCHS_BASELINE = 10
EPOCHS_KFOLD = 30
K_FOLDS = 5
GRID_STEP = 0.05
THRESHOLD = 0.5
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

# Arquiteturas (Seção 2.2 - 11 CNNs avaliadas)
ALL_CNNS = [
    "DenseNet121",
    "ResNet50",
    "ResNet101",
    "InceptionV3",
    "MobileNetV2",
    "EfficientNetB0",
    "EfficientNetB1",
    "EfficientNetB2",
    "EfficientNetB3",
    "EfficientNetB4",
    "VGG19",
]

# Top-5 selecionadas (Algoritmo 1 / Tabela 2)
TOP5_CNNS = [
    "DenseNet121",
    "ResNet50",
    "InceptionV3",
    "MobileNetV2",
    "EfficientNetB2",
]

# Caminhos padrão
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATASET_DIR = ROOT_DIR / "Dataset"
DATASET_SPLIT_DIR = ROOT_DIR / "Dataset_Split"
PROBS_DIR = ROOT_DIR / "probs"
WEIGHTS_DIR = ROOT_DIR / "weights"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Saídas padronizadas
RESULT_TABLE1 = RESULTS_DIR / "tabela1_holdout_11cnns.xlsx"
RESULT_TABLE2 = RESULTS_DIR / "tabela2_kfold_top5.xlsx"
RESULT_TABLE3 = RESULTS_DIR / "tabela3_ensembles.xlsx"
RESULT_GRID = RESULTS_DIR / "grid_search_weights.csv"

# Notas de reprodução:
# - Divergência de split: Separar_Dataset.py cria pastas train/val/test em
#   80/10/10; o artigo reporta hold-out 80/20. Na prática, val+test compõem
#   os 20% de avaliação, mas a nomenclatura em pastas difere do texto.
#
# - Arquivos de probs/ USADOS na reprodução das Tabelas 2-3:
#   - probs/y_test-folds.npy
#   - probs/{Model}_fold{k}_test70_probs.npy
#   Modelos top-5: DenseNet121, ResNet50, InceptionV3, MobileNetV2, EfficientNetB2
#
# - Arquivos de probs/ LEGADO (hold-out antigo/3 modelos, não usados na Tabela 3):
#   - probs/y_val.npy
#   - probs/{Model}_val_probs.npy
