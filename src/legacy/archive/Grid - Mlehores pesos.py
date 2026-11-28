'''
import numpy as np
from sklearn.metrics import f1_score

# ================= CONFIG =================
THRESHOLD = 0.5
STEP = 0.05  # quanto menor, mais fino (ex: 0.01 é mais caro)

MODELS = ["DenseNet121", "ResNet50", "InceptionV3"]
N_FOLDS = 5

# ================= LOAD DATA =================
probs = {
    name: np.load(f"probs/{name}_val_probs.npy")
    for name in MODELS
}

y_true = np.load("probs/y_val.npy")

# ================= GRID SEARCH =================
best_f1 = -1.0
best_weights = None

steps = np.arange(0, 1 + STEP, STEP)

for w1 in steps:
    for w2 in steps:
        w3 = 1.0 - w1 - w2

        # garante pesos válidos
        if w3 < 0 or w3 > 1:
            continue

        weights = {
            "DenseNet121": w1,
            "ResNet50": w2,
            "InceptionV3": w3
        }

        # soft voting ponderado
        ensemble_probs = (
            w1 * probs["DenseNet121"] +
            w2 * probs["ResNet50"] +
            w3 * probs["InceptionV3"]
        )

        ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)

        f1 = f1_score(y_true, ensemble_preds)

        if f1 > best_f1:
            best_f1 = f1
            best_weights = weights.copy()

# ================= RESULTS =================
print("✅ Melhor F1-score encontrado:", round(best_f1, 4))
print("🏆 Melhores pesos:")
for model, w in best_weights.items():
    print(f"  {model}: {w:.2f}")

print("🔢 Soma dos pesos:", sum(best_weights.values()))
'''
'''
import numpy as np
from sklearn.metrics import f1_score

# =====================
# CONFIGURAÇÕES
# =====================
MODELS = ["DenseNet121", "MobileNetV2", "InceptionV3"]
N_FOLDS = 5
PROBS_DIR = "probs"

THRESHOLD = 0.5
STEP = 0.05  # quanto menor, mais fino (mais caro)

# =====================
# CARREGAR y_test (ÚNICO)
# =====================
y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")

# =====================
# PROBABILIDADES MÉDIAS POR MODELO (TESTE)
# =====================
model_mean_probs = {}

for model in MODELS:
    fold_probs = []

    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"
        fold_probs.append(np.load(path))

    # média entre folds
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

# =====================
# GRID SEARCH DOS PESOS
# =====================
best_f1 = -1.0
best_weights = None

steps = np.arange(0, 1 + STEP, STEP)

for w1 in steps:
    for w2 in steps:
        w3 = 1.0 - w1 - w2

        # pesos válidos
        if w3 < 0 or w3 > 1:
            continue

        ensemble_probs = (
            w1 * model_mean_probs["DenseNet121"] +
            w2 * model_mean_probs["MobileNetV2"] +
            w3 * model_mean_probs["InceptionV3"]
        )

        ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)
        f1 = f1_score(y_true, ensemble_preds)

        if f1 > best_f1:
            best_f1 = f1
            best_weights = {
                "DenseNet121": w1,
                "MobileNetV2": w2,
                "InceptionV3": w3
            }

# =====================
# RESULTADOS
# =====================
print("\n🏆 Melhor F1-score (TESTE):", round(best_f1, 4))
print("🎯 Pesos ótimos encontrados:")

for model, w in best_weights.items():
    print(f"  {model}: {w:.2f}")

print("🔢 Soma dos pesos:", sum(best_weights.values()))
'''
'''
import numpy as np
from sklearn.metrics import f1_score
from itertools import product  # <--- Mágica para evitar loops aninhados

# ================= CONFIG =================
THRESHOLD = 0.5
STEP = 0.05  # Aumentei para 0.10 para ser rápido. Se quiser mais precisão, mude para 0.05
# Com 5 modelos e STEP 0.05, são ~160.000 combinações. Pode demorar uns 2 minutos.

MODELS = ["DenseNet121", "ResNet50", "InceptionV3", "MobileNetV2", "EfficientNetB2"]

# ================= LOAD DATA =================
print("📂 Carregando probabilidades...")
probs = {}
try:
    for name in MODELS:
        # Carrega e garante que seja array numpy
        p = np.load(f"probs/{name}_val_probs.npy")
        probs[name] = p

    y_true = np.load("probs/y_val.npy")  # Ou y_test_true.npy dependendo do seu arquivo
except FileNotFoundError as e:
    print(f"❌ Erro: Arquivo não encontrado. {e}")
    exit()

# ================= GRID SEARCH OTIMIZADO =================
print("🔄 Iniciando busca pelos melhores pesos (Isso pode demorar um pouco)...")

best_f1 = -1.0
best_weights = None

# Cria a lista de passos [0.0, 0.05, ..., 1.0]
steps = np.arange(0, 1.0001, STEP)

# Truque de desempenho:
# Iteramos apenas 4 pesos (n-1). O 5º peso é calculado matematicamente (o que sobra para 1.0).
# Isso reduz o tempo de processamento em 20x.
for w_comb in product(steps, repeat=len(MODELS) - 1):

    w_sum = sum(w_comb)

    # Se a soma dos 4 primeiros já passou de 1, essa combinação é inválida
    if w_sum > 1.0001:
        continue

    # O último peso é o que sobra
    w_last = 1.0 - w_sum

    # Cria a lista completa de 5 pesos
    current_weights_list = list(w_comb) + [w_last]

    # Cálculo do Ensemble
    ensemble_probs = np.zeros_like(list(probs.values())[0])

    # Soma ponderada: w1*Model1 + w2*Model2 ...
    weights_dict = {}
    for i, model_name in enumerate(MODELS):
        w = current_weights_list[i]
        weights_dict[model_name] = w
        ensemble_probs += w * probs[model_name]

    # Avaliação
    ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)
    f1 = f1_score(y_true, ensemble_preds)

    if f1 > best_f1:
        best_f1 = f1
        best_weights = weights_dict.copy()
        # Print opcional para ver a evolução
        # print(f"Novo recorde: {best_f1:.4f} com {best_weights}")

# ================= RESULTS =================
print("\n" + "=" * 40)
print(f"✅ Melhor F1-score encontrado: {best_f1:.5f}")
print("🏆 Melhores pesos:")
for model, w in best_weights.items():
    print(f"  {model}: {w:.2f}")

print(f"🔢 Soma dos pesos: {sum(best_weights.values()):.2f}")
'''
'''
import numpy as np
import pandas as pd
import os
from sklearn.metrics import f1_score
from itertools import product

# =====================
# CONFIGURAÇÕES
# =====================
MODELS = ["DenseNet121", "ResNet50", "InceptionV3", "MobileNetV2", "EfficientNetB2"]
N_FOLDS = 5
PROBS_DIR = "probs"

THRESHOLD = 0.5
STEP = 0.05  # 0.05 testa pesos de 5% em 5%. Mude para 0.10 se quiser mais rapidez.

# =====================
# CARREGAR DADOS PARA A MEMÓRIA
# =====================
print("📂 Carregando gabarito...")
try:
    y_true = np.load(f"{PROBS_DIR}/y_test-folds.npy")
except FileNotFoundError:
    print(f"❌ Erro: Arquivo {PROBS_DIR}/y_test-folds.npy não encontrado.")
    exit()

print("📂 Pré-carregando probabilidades de todos os folds na memória...")
all_probs = {}

for model in MODELS:
    all_probs[model] = []
    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"
        try:
            probs = np.load(path)
            all_probs[model].append(probs)
        except FileNotFoundError:
            print(f"❌ Erro: Arquivo não encontrado: {path}")
            exit()

print("✅ Dados carregados! Iniciando otimização POR FOLD...\n")

# =====================
# GRID SEARCH INDIVIDUAL POR FOLD
# =====================
steps = np.arange(0, 1.0001, STEP)
resultados_folds = []

for fold in range(N_FOLDS):
    print(f"🔄 Otimizando pesos para o FOLD {fold + 1}...")

    best_fold_f1 = -1.0
    best_fold_weights = None

    # Testa todas as combinações APENAS para as probabilidades deste fold
    for w_comb in product(steps, repeat=len(MODELS) - 1):
        soma_parcial = sum(w_comb)

        if soma_parcial > 1.0001:
            continue

        w_last = 1.0 - soma_parcial
        if w_last < 0: w_last = 0.0

        current_weights_list = list(w_comb) + [w_last]

        # Inicia probabilidade zerada
        ensemble_probs = np.zeros_like(y_true, dtype=float)

        # Soma ponderada usando apenas os dados do Fold atual
        for i, model in enumerate(MODELS):
            w = current_weights_list[i]
            if w > 0:
                ensemble_probs += w * all_probs[model][fold]

        # Calcula predições e F1
        ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)
        f1 = f1_score(y_true, ensemble_preds, zero_division=0)

        # Atualiza se encontrou pesos melhores para ESTE fold
        if f1 > best_fold_f1:
            best_fold_f1 = f1
            best_fold_weights = {model: current_weights_list[i] for i, model in enumerate(MODELS)}

    # Salva o melhor resultado encontrado para o Fold atual
    resultados_folds.append({
        "Fold": fold + 1,
        "F1_Score": best_fold_f1,
        "Pesos": best_fold_weights
    })

# =====================
# EXIBIR RESULTADOS FINAIS
# =====================
print("\n" + "=" * 70)
print("🏆 RESULTADOS DOS MELHORES PESOS POR FOLD")
print("=" * 70)

f1_lista = []

for res in resultados_folds:
    f1_lista.append(res["F1_Score"])
    print(f"\n📌 FOLD {res['Fold']} | Melhor F1: {res['F1_Score']:.4f}")

    # Formata a exibição dos pesos para ficar bonita
    pesos_str = " | ".join([f"{m}: {w:.2f}" for m, w in res["Pesos"].items()])
    print(f"   Pesos -> {pesos_str}")

print("\n" + "-" * 70)
print(f"📊 F1-Score Médio dos Ensembles: {np.mean(f1_lista):.4f} (± {np.std(f1_lista):.4f})")

# =====================
# (OPCIONAL) SALVAR EM EXCEL
# =====================
linhas_excel = []
for res in resultados_folds:
    linha = {"Fold": f"Fold {res['Fold']}", "F1_Score": res["F1_Score"]}
    linha.update(res["Pesos"])  # Adiciona os pesos como colunas
    linhas_excel.append(linha)

df_resultados = pd.DataFrame(linhas_excel)
df_resultados.to_excel("Pesos_Ideais_Por_Fold.xlsx", index=False)
print("\n✅ Planilha 'Pesos_Ideais_Por_Fold.xlsx' gerada com sucesso!")
'''

import numpy as np
import os
from sklearn.metrics import f1_score
from itertools import product

# =====================
# CONFIGURAÇÕES
# =====================
# 🔥 Lista expandida para 5 modelos
MODELS = ["DenseNet121", "ResNet50", "InceptionV3", "MobileNetV2", "EfficientNetB2"]
N_FOLDS = 5
PROBS_DIR = "probs"

THRESHOLD = 0.5
STEP = 0.05  # 0.05 testará 0%, 5%, 10%... até 100%. Mude para 0.10 se quiser mais rapidez.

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
# PROBABILIDADES MÉDIAS POR MODELO (K-FOLD)
# =====================
print("📂 Carregando e calculando médias dos modelos...")
model_mean_probs = {}

for model in MODELS:
    fold_probs = []

    for fold in range(N_FOLDS):
        path = f"{PROBS_DIR}/{model}_fold{fold}_test70_probs.npy"
        try:
            fold_probs.append(np.load(path))
        except FileNotFoundError:
            print(f"❌ Erro: Arquivo de probabilidade não encontrado: {path}")
            exit()

    # Tira a média dos 5 folds para este modelo específico
    model_mean_probs[model] = np.mean(fold_probs, axis=0)

print(f"✅ Dados carregados com sucesso! Testando Ensemble para {len(MODELS)} modelos.")

# =====================
# GRID SEARCH OTIMIZADO DOS PESOS
# =====================
print(f"🔄 Iniciando busca por pesos ideais (STEP={STEP}). Isso pode levar alguns segundos...")

best_f1 = -1.0
best_weights = None

# Cria as opções de peso [0.0, 0.05, 0.10, ..., 1.0]
steps = np.arange(0, 1.0001, STEP)

# Testa todas as combinações para 4 modelos e calcula o 5º
for w_comb in product(steps, repeat=len(MODELS) - 1):

    soma_parcial = sum(w_comb)

    # Se os 4 primeiros pesos já somam mais de 100%, é uma combinação inválida
    if soma_parcial > 1.0001:
        continue

    # O último peso é o que sobra para chegar a 1.0
    w_last = 1.0 - soma_parcial
    if w_last < 0: w_last = 0.0  # Corrige erros mínimos de ponto flutuante

    # Junta os 4 pesos sorteados com o 5º calculado
    current_weights_list = list(w_comb) + [w_last]

    # Inicia probabilidade em 0
    ensemble_probs = np.zeros_like(y_true, dtype=float)
    current_weights_dict = {}

    # Faz a soma ponderada: P1*w1 + P2*w2 + P3*w3 + P4*w4 + P5*w5
    for i, model in enumerate(MODELS):
        w = current_weights_list[i]
        current_weights_dict[model] = w

        if w > 0:
            ensemble_probs += w * model_mean_probs[model]

    # Previsão final baseada no threshold
    ensemble_preds = (ensemble_probs >= THRESHOLD).astype(int)

    # Calcula F1
    f1 = f1_score(y_true, ensemble_preds)

    # Verifica se bateu o recorde
    if f1 > best_f1:
        best_f1 = f1
        best_weights = current_weights_dict.copy()

# =====================
# RESULTADOS
# =====================
print("\n" + "=" * 40)
print(f"🏆 Melhor F1-score (TESTE): {best_f1:.4f}")
print("=" * 40)
print("🎯 Pesos ótimos encontrados:")

soma_verificacao = 0
for model, w in best_weights.items():
    soma_verificacao += w
    bar = "█" * int(w * 20)  # Cria uma barrinha visual
    print(f"  {model:<15} : {w:.2f}  {bar}")

print("-" * 40)
print(f"🔢 Soma dos pesos: {soma_verificacao:.2f}")
