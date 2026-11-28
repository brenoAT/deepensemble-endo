'''
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

THRESHOLD = 0.5
WEIGHTS = {
    "DenseNet121": 0.05,
    "ResNet50": 0.05,
    "InceptionV3": 0.00,
    "MobileNetV2": 0.40,
    "EfficientNetB2": 0.45,
}

probs = {
    name: np.load(f"probs/{name}_val_probs.npy")
    for name in WEIGHTS.keys()
}

y_true = np.load("probs/y_val.npy")

numerator = np.zeros_like(y_true, dtype="float32")#array com mesmo tamanho de y_true, contendo apenas zeros
denominator = sum(WEIGHTS.values())

for model_name, weight in WEIGHTS.items():
    numerator += weight * probs[model_name]

ensemble_probs = numerator / denominator
ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)

acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds)
recall = recall_score(y_true, ensemble_preds)
f1 = f1_score(y_true, ensemble_preds)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

auc_roc = roc_auc_score(y_true, ensemble_probs)
auc_pr = average_precision_score(y_true, ensemble_probs)

results = {
    "Modelo": "Weighted Soft Voting",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel("Resultados_Ensemble_Weighted_Soft_Voting.xlsx", index=False)

print("Ensemble Weighted Soft Voting finalizado\n")
print(df)
'''
'''
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# =====================
# CONFIGURAÇÕES
# =====================
THRESHOLD = 0.5
N_FOLDS = 5
PROBS_DIR = "probs"

WEIGHTS = {
    "DenseNet121": 0.45,
    "MobileNetV2": 0.54,
    "InceptionV3": 0.00
}

# =====================
# CARREGAR y_test (ÚNICO)
# =====================
y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")

# =====================
# PROBABILIDADES MÉDIAS POR MODELO (K-FOLD)
# =====================
model_mean_probs = {}

for model in WEIGHTS.keys():
    fold_probs = []

    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"
        fold_probs.append(np.load(path))

    # média das probabilidades dos folds
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# WEIGHTED SOFT VOTING
# =====================
numerator = np.zeros_like(y_true, dtype="float32")
denominator = sum(WEIGHTS.values())

for model, weight in WEIGHTS.items():
    numerator += weight * model_mean_probs[model]

ensemble_probs = numerator / denominator
ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)

# =====================
# MÉTRICAS
# =====================
acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds)
recall = recall_score(y_true, ensemble_preds)
f1 = f1_score(y_true, ensemble_preds)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

auc_roc = roc_auc_score(y_true, ensemble_probs)
auc_pr = average_precision_score(y_true, ensemble_probs)

# =====================
# RESULTADOS
# =====================
results = {
    "Modelo": "Weighted Soft Voting (K-Fold Ensemble no Test)",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel(
    "Resultados_Ensemble_Weighted_Soft_Voting-3Models.xlsx",
    index=False
)

print("\n✅ Ensemble Weighted Soft Voting FINAL (Opção 2) concluído")
print(df)
'''

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# =====================
# CONFIGURAÇÕES
# =====================
THRESHOLD = 0.5
N_FOLDS = 5
PROBS_DIR = "probs"

# 🔥 ADICIONEI OS 5 MODELOS AQUI
# Substitua estes valores (0.20) pelos pesos ideais que
# o script anterior (Grid Search) encontrou para você.
WEIGHTS = {
    "DenseNet121": 0.05,
    "ResNet50": 0.30,
    "InceptionV3": 0.40,
    "MobileNetV2": 0.05,
    "EfficientNetB2": 0.20
}

# =====================
# CARREGAR y_test (ÚNICO)
# =====================
try:
    y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")
except FileNotFoundError:
    print(f"❌ Erro: Arquivo {PROBS_DIR}/y_test-folds.npy não encontrado.")
    exit()

# =====================
# PROBABILIDADES MÉDIAS POR MODELO (K-FOLD)
# =====================
model_mean_probs = {}

for model in WEIGHTS.keys():
    fold_probs = []

    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"

        try:
            fold_probs.append(np.load(path))
        except FileNotFoundError:
            print(f"❌ Erro: Arquivo {path} não encontrado. Certifique-se de que os 5 folds terminaram de rodar.")
            exit()

    # Média das probabilidades dos 5 folds para ESTE modelo específico
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# WEIGHTED SOFT VOTING (ENSEMBLE DOS MODELOS)
# =====================
numerator = np.zeros_like(y_true, dtype="float32")

# A soma dos pesos garante que, mesmo que você digite pesos que não
# somem exatamente 1.0 (ex: 0.3, 0.4, 0.5), o resultado final continuará entre 0 e 1.
denominator = sum(WEIGHTS.values())

for model, weight in WEIGHTS.items():
    numerator += weight * model_mean_probs[model]

# Probabilidade final combinada dos 5 modelos
ensemble_probs = numerator / denominator

# Converte probabilidade (ex: 0.73) em classe binária (1) baseado no Threshold
ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)

# =====================
# MÉTRICAS
# =====================
acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds)
recall = recall_score(y_true, ensemble_preds)
f1 = f1_score(y_true, ensemble_preds)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

auc_roc = roc_auc_score(y_true, ensemble_probs)
auc_pr = average_precision_score(y_true, ensemble_probs)

# =====================
# RESULTADOS
# =====================
results = {
    "Modelo": "Weighted Soft Voting (5 Modelos K-Fold)",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel(
    "Resultados70_Ensemble_5Modelos_Weighted_Final.xlsx",
    index=False
)

print("\n✅ Ensemble Weighted Soft Voting FINAL (5 Modelos) concluído com sucesso!")
print("\nMatriz de Confusão:")
print(f"VN: {tn} | FP: {fp}")
print(f"FN: {fn} | VP: {tp}")
print("\nMétricas:")
print(df.to_string(index=False))
