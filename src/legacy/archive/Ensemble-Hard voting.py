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
MODELS = ["DenseNet121", "ResNet50", "InceptionV3"]
#Carrega as probabilidades
probs = {
    name: np.load(f"probs/{name}_val_probs.npy")
    for name in MODELS
}

y_true = np.load("probs/y_val.npy")

binary_preds = []

for name in MODELS:
    preds = (probs[name] >= THRESHOLD).astype(int)#Define se o voto de cada modelo é maior ou menor que 0.5
    binary_preds.append(preds)

binary_preds = np.stack(binary_preds, axis=1)

# maioria dos votos
ensemble_preds = (np.sum(binary_preds, axis=1) >= (len(MODELS) / 2)).astype(int)

#métricas
acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds)
recall = recall_score(y_true, ensemble_preds)
f1 = f1_score(y_true, ensemble_preds)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

# Para AUC usamos média das probabilidades
mean_probs = np.mean(np.stack(list(probs.values()), axis=1), axis=1)
auc_roc = roc_auc_score(y_true, mean_probs)
auc_pr = average_precision_score(y_true, mean_probs)

results = {
    "Modelo": "Hard Voting (Majority Voting)",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel("Resultados_Ensemble_Hard_Voting.xlsx", index=False)
print("Ensemble Hard Voting finalizado\n")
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

    # média entre os folds → modelo final
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# HARD VOTING
# =====================
binary_preds = []

for model in MODELS:
    preds = (model_mean_probs[model] >= THRESHOLD).astype(int)
    binary_preds.append(preds)

binary_preds = np.stack(binary_preds, axis=1)

ensemble_preds = (
    np.sum(binary_preds, axis=1) >= (len(MODELS) / 2)
).astype(int)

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

# Soft voting para AUC
mean_probs = np.mean(
    np.stack(list(model_mean_probs.values()), axis=1),
    axis=1
)

auc_roc = roc_auc_score(y_true, mean_probs)
auc_pr = average_precision_score(y_true, mean_probs)

# =====================
# RESULTADOS
# =====================
results = {
    "Modelo": "Hard Voting (K-Fold Ensemble no Test)",
    "Accuracy": acc,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1-score": f1,
    "AUC-ROC": auc_roc,
    "AUC-PR": auc_pr
}

df = pd.DataFrame([results])
df.to_excel("Resultados_Ensemble-HardVoting_Final_Test.xlsx", index=False)

print("\n✅ Ensemble Hard Voting FINAL (Opção 2) concluído")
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

# Expandido para 5 modelos
MODELS = ["DenseNet121", "ResNet50", "InceptionV3", "MobileNetV2", "EfficientNetB2"]

# =====================
# CARREGAR y_test (ÚNICO)
# =====================
print("📂 Carregando gabarito...")
try:
    y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")
except FileNotFoundError:
    print(f"❌ Erro: Arquivo {PROBS_DIR}/y_test-folds.npy não encontrado.")
    exit()

# =====================
# 1. PROBABILIDADES MÉDIAS POR MODELO (K-FOLD)
# =====================
print("📂 Carregando predições e processando folds...")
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

    # Tira a média dos 5 folds para consolidar o modelo final
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# 2. HARD VOTING (VOTO MAJORITÁRIO)
# =====================
print("🗳️ Calculando votos do Hard Voting (Maioria Simples)...")
binary_preds = []

# Para cada modelo, aplica o threshold e converte para voto seco (0 ou 1)
for model in MODELS:
    preds = (model_mean_probs[model] >= THRESHOLD).astype(int)
    binary_preds.append(preds)

# Empilha os votos. Fica no formato: [voto_modelo1, voto_modelo2, ..., voto_modelo5]
binary_preds = np.stack(binary_preds, axis=1)

# Se a soma dos votos for >= 2.5 (ou seja, 3, 4 ou 5 votos), a classe final é 1.
ensemble_preds = (
    np.sum(binary_preds, axis=1) >= (len(MODELS) / 2.0)
).astype(int)

# =====================
# 3. MÉTRICAS FINAIS
# =====================
acc = accuracy_score(y_true, ensemble_preds)
precision = precision_score(y_true, ensemble_preds, zero_division=0)
recall = recall_score(y_true, ensemble_preds, zero_division=0)
f1 = f1_score(y_true, ensemble_preds, zero_division=0)

cm = confusion_matrix(y_true, ensemble_preds)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

# -----------------------------------------------------
# CÁLCULO DE AUC (Usa-se Soft Voting como "proxy")
# O Hard Voting não gera probabilidades contínuas (só 0 e 1),
# então as métricas de AUC não funcionam direito com ele.
# A solução padrão na literatura é usar a probabilidade média (Soft) para traçar a curva ROC.
# -----------------------------------------------------
mean_probs = np.mean(list(model_mean_probs.values()), axis=0)

auc_roc = roc_auc_score(y_true, mean_probs)
auc_pr = average_precision_score(y_true, mean_probs)

# =====================
# 4. EXIBIÇÃO E SALVAMENTO
# =====================
results = {
    "Modelo": "Hard Voting (Média K-Fold -> Voto Seco)",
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
print("🏆 RESULTADOS FINAIS DO ENSEMBLE (HARD VOTING)")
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
print(f" VN (Saudável Correto): {tn:<4} | FP (Falso Alarme)  : {fp}")
print(f" FN (Deixou passar)   : {fn:<4} | VP (Doente Correto): {tp}")

arquivo_saida = "Resultados_5Models_Hard_Voting.xlsx"
df_final.to_excel(arquivo_saida, index=False)
print(f"\n✅ Planilha salva com sucesso: '{arquivo_saida}'")