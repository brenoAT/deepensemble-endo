import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. FUNÇÃO DE PRÉ-PROCESSAMENTO (Expandida)
# ==========================================
def preprocess_image(img, method='none'):
    # Redimensiona para garantir que todas fiquem do mesmo tamanho no plot
    img = cv2.resize(img, (224, 224))
    method = method.lower()

    if method == 'clahe':
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

    elif method == 'grayscale':
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    elif method == 'hsv':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    elif method == 'ycrcb':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)

    elif method == 'yuv':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)

    elif method == 'xyz':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2XYZ)

    elif method == 'none':
        pass

    return img


# ==========================================
# 2. BUSCAR IMAGENS ALEATÓRIAS
# ==========================================
# Ajuste para o caminho real da sua pasta de treino
BASE_DIR = 'Dataset_Split-T-T/train'

pasta_normal = os.path.join(BASE_DIR, 'Normal')
pasta_anomalia = os.path.join(BASE_DIR, 'N_Normal')

try:
    img_normal_name = random.choice(os.listdir(pasta_normal))
    img_anomalia_name = random.choice(os.listdir(pasta_anomalia))

    path_normal = os.path.join(pasta_normal, img_normal_name)
    path_anomalia = os.path.join(pasta_anomalia, img_anomalia_name)
except FileNotFoundError:
    print(f"❌ Erro: Não foi possível encontrar as pastas em '{BASE_DIR}'.")
    exit()

# Lê as imagens (OpenCV lê em BGR) e converte para RGB para o plot ficar correto
img_normal = cv2.cvtColor(cv2.imread(path_normal), cv2.COLOR_BGR2RGB)
img_anomalia = cv2.cvtColor(cv2.imread(path_anomalia), cv2.COLOR_BGR2RGB)

# ==========================================
# 3. PLOTAR O GRID DE COMPARAÇÃO (7 COLUNAS)
# ==========================================
metodos = ['none', 'clahe', 'grayscale', 'hsv', 'ycrcb', 'yuv', 'xyz']
titulos = ['Original (RGB)', 'CLAHE', 'Cinza', 'HSV*', 'YCrCb*', 'YUV*', 'XYZ*']

# Aumentei o figsize para 28x8 para caber as 7 colunas sem amassar
fig, axes = plt.subplots(nrows=2, ncols=7, figsize=(28, 8))
fig.suptitle("Comparação de Técnicas e Espaços de Cor em Endoscopia", fontsize=24, fontweight='bold', y=0.98)

imagens_originais = [img_normal, img_anomalia]
nomes_classes = ['Normal', 'Não Normal']

for linha_idx, (img_orig, classe) in enumerate(zip(imagens_originais, nomes_classes)):
    for col_idx, (metodo, titulo) in enumerate(zip(metodos, titulos)):

        # Aplica o filtro da vez
        img_processada = preprocess_image(img_orig.copy(), method=metodo)

        ax = axes[linha_idx, col_idx]
        ax.imshow(img_processada)
        ax.axis('off')

        if linha_idx == 0:
            ax.set_title(titulo, fontsize=16, pad=10)

        if col_idx == 0:
            ax.text(-0.1, 0.5, classe, transform=ax.transAxes, fontsize=18,
                    fontweight='bold', va='center', ha='right', rotation=90)

# Nota de rodapé científica explicando as cores falsas
nota_rodape = (
    "*Nota: HSV, YCrCb, YUV e XYZ aparecem com 'cores falsas' porque o matplotlib desenha a imagem "
    "assumindo que o Canal 1 é Vermelho, Canal 2 é Verde e Canal 3 é Azul."
)
fig.text(0.5, 0.02, nota_rodape, ha='center', fontsize=14, color='gray', style='italic')

plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])

# ==========================================
# 4. SALVAR A IMAGEM (Evita o erro do PyCharm/Linux)
# ==========================================
nome_arquivo = "Demonstracao_Filtros_e_Cores.png"
plt.savefig(nome_arquivo, dpi=300, bbox_inches='tight')
print(f"✅ Sucesso! A imagem comparativa foi salva como '{nome_arquivo}'.")
print("Abra o arquivo gerado na pasta do seu projeto para visualizar o resultado em alta resolução.")