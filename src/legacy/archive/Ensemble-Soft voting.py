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

MODELS = [
    "DenseNet121",
    "ResNet50",
    "InceptionV3"
]
probs = {
    name: np.load(f"probs/{name}_val_probs.npy")
    for name in MODELS
}

y_true = np.load("probs/y_val.npy")

#média simples das probabilidades
mean_probs = np.mean(
    np.stack(list(probs.values()), axis=1),
    axis=1
)

#decisão final
ensemble_preds = (mean_probs >= THRESHOLD).astype(int)

acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds)
recall = recall_score(y_true, ensemble_preds)
f1 = f1_score(y_true, ensemble_preds)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

auc_roc = roc_auc_score(y_true, mean_probs)
auc_pr = average_precision_score(y_true, mean_probs)

results = {
    "Modelo": "Soft Voting",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel("Resultados_Augmentation_Ensemble_Soft_Voting.xlsx", index=False)
print("Ensemble Soft Voting finalizado\n")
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
MODELS = ["DenseNet121", "ResNet50", "InceptionV3"]
N_FOLDS = 5
PROBS_DIR = "probs"

# =====================
# CARREGAR y_test (ÚNICO)
# =====================
y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")

# =====================
# PROBABILIDADES MÉDIAS POR MODELO (K-FOLD)
# =====================
model_mean_probs = {}

for model in MODELS:
    fold_probs = []

    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"
        fold_probs.append(np.load(path))

    # média entre os folds → probabilidade final do modelo
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# SOFT VOTING
# =====================
mean_probs = np.mean(
    np.stack(list(model_mean_probs.values()), axis=1),
    axis=1
)

ensemble_preds = (mean_probs >= THRESHOLD).astype(int)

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

auc_roc = roc_auc_score(y_true, mean_probs)
auc_pr = average_precision_score(y_true, mean_probs)

# =====================
# RESULTADOS
# =====================
results = {
    "Modelo": "Soft Voting (K-Fold Ensemble no Test)",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel("Resultados_Ensemble_Soft_Voting_Final_Test.xlsx", index=False)

print("\n✅ Ensemble Soft Voting FINAL (Opção 2) concluído")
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

MODELS = ["DenseNet121", "ResNet50", "InceptionV3", "MobileNetV2", "EfficientNetB2"]

# =====================
# CARREGAR y_test (ÚNICO)
# =====================
try:
    y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")
except FileNotFoundError:
    print(f"❌ Erro: Arquivo {PROBS_DIR}/y_test-folds.npy não encontrado.")
    exit()

# =====================
# 1. PROBABILIDADES MÉDIAS POR MODELO (K-FOLD)
# =====================
print("📂 Carregando e processando os folds...")
model_mean_probs = {}

for model in MODELS:
    fold_probs = []

    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"
        try:
            fold_probs.append(np.load(path))
        except FileNotFoundError:
            print(f"❌ Erro: Arquivo {path} não encontrado.")
            exit()

    # Tira a média dos 5 folds para o modelo atual
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# 2. SOFT VOTING SIMPLES (MÉDIA GERAL)
# =====================
print("🧠 Calculando a média geral do Soft Voting...")

# Pega as probabilidades médias dos 5 modelos, empilha e tira a média geral
mean_probs_final = np.mean(list(model_mean_probs.values()), axis=0)

# Aplica o Threshold
ensemble_preds = (mean_probs_final >= THRESHOLD).astype(int)

# =====================
# 3. MÉTRICAS FINAIS (UMA ÚNICA VEZ)
# =====================
acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds, zero_division=0)
recall = recall_score(y_true, ensemble_preds, zero_division=0)
f1 = f1_score(y_true, ensemble_preds, zero_division=0)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

auc_roc = roc_auc_score(y_true, mean_probs_final)
auc_pr = average_precision_score(y_true, mean_probs_final)

# =====================
# 4. EXIBIÇÃO E SALVAMENTO
# =====================
results = {
    "Modelo": "Soft Voting Simples (Média Completa)",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df_final = pd.DataFrame([results])

print("\n" + "="*50)
print("🏆 RESULTADOS FINAIS DO ENSEMBLE (SOFT VOTING)")
print("="*50)
print(f"  F1-Score   : {f1:.4f}")
print(f"  Accuracy   : {acc:.4f}")
print(f"  Precision  : {precision:.4f}")
print(f"  Recall     : {recall:.4f}")
print(f"  Specificity: {specificity:.4f}")
print(f"  AUC-ROC    : {auc_roc:.4f}")
print(f"  AUC-PR     : {auc_pr:.4f}")
print("-" * 50)
print("Matriz de Confusão:")
print(f" VN (Saudável Correto): {tn} | FP (Falso Alarme)  : {fp}")
print(f" FN (Deixou passar)   : {fn} | VP (Doente Correto): {tp}")

arquivo_saida = "Resultados_5Models_Soft_Voting_Simples.xlsx"
df_final.to_excel(arquivo_saida, index=False)
print(f"\n✅ Planilha salva com sucesso: '{arquivo_saida}'")