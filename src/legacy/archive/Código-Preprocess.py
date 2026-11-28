import numpy as np
import pandas as pd
import os
import cv2
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score
from sklearn.metrics import precision_recall_curve
#Redes Neurais Pré-Treinadas (Transfer Learning) Você pode reutilizar suas camadas convolucionais e apenas adaptar as camadas finais para o seu problema.
#VGG16 – simples e clássica, boa para comparar resultados. Xception – arquitetura baseada em separação de convoluções. DenseNet121 – conecta cada camada a todas as anteriores (eficiente).
#InceptionV3 – usa blocos “Inception” com múltiplos tamanhos de filtros. ResNet (50/101/152) – usa skip connections para treinar redes muito profundas.
#EfficientNet (B0–B4, V2B0) – equilíbrio entre acurácia e eficiência computacional. ConvNeXtSmall – versão moderna, baseada em ideias do Vision Transformer.
#InceptionResNetV2 – híbrido de Inception e ResNet.
from tensorflow.keras.applications import (VGG16, VGG19, Xception, DenseNet121, InceptionV3,
    ResNet50, ResNet101, ResNet152,
    EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3, EfficientNetB4,
    ConvNeXtSmall, InceptionResNetV2, EfficientNetV2B0, MobileNetV2
)
from sklearn.model_selection import StratifiedKFold


from tensorflow.keras.models import Model
#Dense: camada totalmente conectada (neurônios finais).
#GlobalAveragePooling2D: reduz o mapa de características para um vetor (usado antes das camadas densas).
#Input: define o formato da entrada do modelo.
#Dropout: técnica de regularização para evitar overfitting.
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout
#Sequential: cria modelos em sequência linear (camada sobre camada).
#Model: modelo mais flexível (usado quando há múltiplas entradas/saídas ou blocos complexos).
from tensorflow.keras.models import Sequential, Model
#Adam é um otimizador eficiente e amplamente usado, ajusta dinamicamente a taxa de aprendizado.
from tensorflow.keras.optimizers import Adam
#Callback que salva automaticamente o melhor modelo durante o treinamento (por exemplo, aquele com maior acurácia de validação).
from tensorflow.keras.callbacks import ModelCheckpoint
#Fornece funções matemáticas de baixo nível para lidar com tensores, limpar sessões, ou definir funções customizadas.
from tensorflow.keras import backend as K
#Gera imagens aumentadas artificialmente (data augmentation) — rotações, zoom, espelhamento etc. Aumenta a variabilidade e reduz o overfitting.
from tensorflow.keras.preprocessing.image import ImageDataGenerator
#Calcula pesos para cada classe com base na sua frequência no dataset. Útil quando o conjunto de dados é desbalanceado (ex: 90% classe A e 10% classe B).
from sklearn.utils.class_weight import compute_class_weight
#Classe base para definir funções de perda personalizadas (caso você precise criar uma própria).
from tensorflow.keras.losses import Loss

from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score
)
import tensorflow as tf
#Garbage Collector — libera memória manualmente. Útil em notebooks ou ambientes com limitação de GPU/CPU, especialmente ao treinar vários modelos consecutivos.
import gc



# ==========================================
# 1. CONFIGURAÇÕES INICIAIS
# ==========================================
os.makedirs("probs", exist_ok=True)

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU configurada com sucesso com Memory Growth.")
    except RuntimeError as e:
        print(f"❌ Erro ao configurar GPU: {e}")


# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# ==========================================
# 2. PRÉ-PROCESSAMENTO MÉDICO (NOVO)
# ==========================================
def preprocess_image(img, method='none'):
    # Redimensiona para garantir o tamanho da CNN
    img = cv2.resize(img, (299, 299))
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

    # 👇 AQUI ESTÃO OS SEUS NOVOS MÉTODOS 👇

    elif method == 'ycrcb':
        # Converte para Luminância (Y) e Crominância (Cr, Cb)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)

    elif method == 'yuv':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)

    elif method == 'xyz':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2XYZ)

    elif method == 'none':
        pass  # Mantém RGB

    else:
        raise ValueError(f"Filtro desconhecido: {method}")

    return img


# ==========================================
# 3. CARREGAMENTO DE DADOS
# ==========================================
def load_dataset(folder):
    """
    Carrega as imagens, ignora corrompidas, converte para RGB e aplica o pré-processamento.
    """
    images = []
    labels = []  # Classe 0 (Normal) ou 1 (N_Normal)

    print(f"📂 Carregando imagens de: {folder}")

    for label, classe in enumerate(['Normal', 'N_Normal']):
        path = os.path.join(folder, classe)

        if not os.path.exists(path):
            print(f"⚠️ Aviso: A pasta {path} não existe.")
            continue

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue  # Pula imagens corrompidas ou inválidas

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 🔥 APLICA O NOVO PRÉ-PROCESSAMENTO AQUI
            img = preprocess_image(img)

            images.append(img)
            labels.append(label)

    print(f"   -> {len(images)} imagens carregadas com sucesso.")
    return np.array(images), np.array(labels)


# ==========================================
# 4. EXTRAÇÃO DE CANAIS
# ==========================================
def extract_selected_channels(images, canais):
    """
    Filtra e combina os canais específicos (RGB, HSV, LUV) desejados.
    """
    converted = []
    for img in images:
        chans = []
        if 'rgb_r' in canais: chans.append(img[:, :, 0])
        if 'rgb_g' in canais: chans.append(img[:, :, 1])
        if 'rgb_b' in canais: chans.append(img[:, :, 2])

        if any(c in canais for c in ['hsv_h', 'hsv_s', 'hsv_v']):
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            if 'hsv_h' in canais: chans.append(hsv[:, :, 0])
            if 'hsv_s' in canais: chans.append(hsv[:, :, 1])
            if 'hsv_v' in canais: chans.append(hsv[:, :, 2])

        if any(c in canais for c in ['luv_l', 'luv_u', 'luv_v']):
            luv = cv2.cvtColor(img, cv2.COLOR_RGB2LUV)
            if 'luv_l' in canais: chans.append(luv[:, :, 0])
            if 'luv_u' in canais: chans.append(luv[:, :, 1])
            if 'luv_v' in canais: chans.append(luv[:, :, 2])

        merged = np.stack(chans, axis=-1)
        converted.append(merged)

    return np.array(converted)


# ==========================================
# 5. EXECUÇÃO DO PIPELINE
# ==========================================
# Melhor combinação de canais encontrada anteriormente
melhor_canais = ['rgb_r', 'rgb_g', 'rgb_b']

# Carregar dados
X_all, y_all = load_dataset('Dataset_Split-T-T/train')
X_test, y_test = load_dataset('Dataset_Split-T-T/test')

# Extração de canais + normalização
print("⚙️ Extraindo canais e normalizando dados (0-1)...")
X_all = extract_selected_channels(X_all, melhor_canais) / 255.0
X_test = extract_selected_channels(X_test, melhor_canais) / 255.0

print("✅ Pipeline de dados concluído!")
print(f"📊 Shape do Treino/Val: {X_all.shape}")
print(f"📊 Shape do Teste    : {X_test.shape}")

import matplotlib.pyplot as plt
import numpy as np
import random


def plot_analise_qualitativa(X, y_true, y_pred, fold_id, num_exemplos=3):
    # Encontrar os índices
    idx_vp = np.where((y_true == 1) & (y_pred == 1))[0]
    idx_vn = np.where((y_true == 0) & (y_pred == 0))[0]
    idx_fp = np.where((y_true == 0) & (y_pred == 1))[0]
    idx_fn = np.where((y_true == 1) & (y_pred == 0))[0]

    categorias = {
        "Verdadeiros Positivos (Doença Correta)": idx_vp,
        "Verdadeiros Negativos (Saudável Correto)": idx_vn,
        "Falsos Positivos (Alarme Falso)": idx_fp,
        "Falsos Negativos (Deixou Passar)": idx_fn
    }

    fig, axes = plt.subplots(nrows=4, ncols=num_exemplos, figsize=(15, 12))
    fig.suptitle(f"Análise Qualitativa - Fold {fold_id}", fontsize=18, fontweight='bold', y=0.98)

    for linha, (nome_cat, indices) in enumerate(categorias.items()):
        if len(indices) == 0:
            for col in range(num_exemplos):
                axes[linha, col].axis('off')
                if col == 0:
                    axes[linha, col].set_title(f"{nome_cat}: NENHUM CASO",
                                               color='green' if 'Falsos' in nome_cat else 'gray')
            continue

        amostras_idx = random.sample(list(indices), min(num_exemplos, len(indices)))

        for col in range(num_exemplos):
            ax = axes[linha, col]
            ax.axis('off')

            if col < len(amostras_idx):
                idx = amostras_idx[col]
                img = X[idx]

                if img.max() <= 1.0:
                    img_plot = np.clip(img, 0, 1)
                else:
                    img_plot = img.astype('uint8')

                ax.imshow(img_plot)

                if col == 0:
                    cor = 'red' if 'Falsos' in nome_cat else 'blue'
                    ax.text(-0.1, 0.5, nome_cat, transform=ax.transAxes, fontsize=12,
                            fontweight='bold', va='center', ha='right', rotation=0, color=cor)

    plt.tight_layout(rect=[0.15, 0.03, 1, 0.95])

    # Salva com o número do fold no nome do arquivo
    nome_arquivo = f"Analise_Qualitativa_Fold_{fold_id}.png"
    plt.savefig(nome_arquivo, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Fecha a figura da memória para não travar o PC
    print(f"📸 Imagem da Análise Qualitativa salva como '{nome_arquivo}'.")

# Focal Loss personalizada: Basicamente a focal loss diminui o peso dos exemplos fáceis e aumenta o dos difíceis.
class BinaryFocalLoss(tf.keras.losses.Loss):#Cria uma classe customizada
    #Métod construtor, onde quanto maior o gamma maior o foco em exemplos difíceis
    def __init__(self, gamma=2.0, class_weight=None, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        #Caso não tenha informado o peso, o Alpha é ajustado. Alpha define quanto cada classe contribui para o cálculo da perda.
        if class_weight is None:
            alpha = 0.25
        else:
            total = class_weight[0] + class_weight[1]
            alpha = class_weight[1] / total  # Normaliza
        self.alpha = tf.constant(alpha, dtype=tf.float32)
    #Onde a função de perda é realmente definida
    def call(self, y_true, y_pred):
        #Garante que os y sejam do mesmo tipo
        y_true = tf.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, K.epsilon(), 1. - K.epsilon())

        # Define a probabilidade da previsão estar correta
        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        # Aplica o peso para as classes
        alpha_t = tf.where(K.equal(y_true, 1), self.alpha, 1. - self.alpha)
        #Retorna com a fórmula de perda
        return -K.mean(alpha_t * K.pow(1 - pt, self.gamma) * K.log(pt))


# F1 métrica compatível com Keras

def f1_metric(y_true, y_pred):
    y_true = K.cast(y_true, 'float32')

    # binariza a predição
    y_pred_binary = K.cast(y_pred > 0.5, 'float32')

    tp = K.sum(y_true * y_pred_binary)
    fp = K.sum((1 - y_true) * y_pred_binary)
    fn = K.sum(y_true * (1 - y_pred_binary))

    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())

    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return f1


# Cria um modelo baseado em trasfer leraning, com os modelos pré-treinados.

def build_model(model_class, input_shape, class_weights=None):
    # Calcula alpha com base nos class_weights fornecidos (para focal loss)
    if class_weights is not None:
        total = class_weights[0] + class_weights[1]
        alpha = class_weights[1] / total  # peso da classe positiva
    else:
        alpha = 0.25  # valor padrão

    # Carrega o modelo pré-treinado, definindo os pesos originais da rede escolhida e removendo as camadas finais
    base_model = model_class(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))

    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D()) #Reduz o mapa de 3d para uma saída 2d
    # Primeira camada densa, com 256 neurônios. Recebe os recursos extraídos da base e aprende padrões mais abstratos
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5)) # Desliga 50% dos neurônios durante o treinamento reduzindo o overtfiting
    model.add(Dense(128, activation='relu')) # Aprende combinações mais refinadas dos padrões aprendidos na camada anterior
    model.add(Dropout(0.3)) # Desliga 30% dos neurônios
    model.add(Dense(1, activation='sigmoid'))  # Camada de classificação, saída binária

    # Etapa final para a configuração do modelo
    model.compile(
        optimizer=Adam(learning_rate=1e-4), # Define como os pesos serão ajustados durante o treinamento
        loss=BinaryFocalLoss(gamma=2.0, class_weight=class_weights),
        metrics=['accuracy', f1_metric]
    )

    del base_model # Libera a memória do modelo
    return model

#Engloba tod o ciclo de vida do treinamento

def evaluate_model(model_class, X_train, y_train, X_val, y_val, fold_id, epochs=30):
    K.clear_session()
    gc.collect()

    # Calcular pesos das classes, com ênfase em classes minoritárias
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    class_weights = dict(zip(np.unique(y_train), class_weights))

    # Construir modelo
    model = build_model(model_class, X_train.shape[1:], class_weights)

    # Checkpoint do melhor modelo
    os.makedirs("weights", exist_ok=True)
    checkpoint_path = f"weights/{model_class.__name__}_fold{fold_id}.weights.h5"

    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_accuracy',#Testar apenas o accuracy solto
        mode="max",


        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )

    # Verificar proporção entre classes, quantas vezes uma classe aparece mais que outra
    class_counts = np.bincount(y_train)
    minority_class = np.argmin(class_counts)
    majority_class = np.argmax(class_counts)
    ratio = class_counts[majority_class] / class_counts[minority_class]

    # Verifica como se dá o desequilibrio entre classes, criando a quantidade necessária para igualar as duas classes
    if ratio >= 1.0:
        print(f"🔁 Desequilíbrio detectado: classe {majority_class} tem {ratio:.2f}x mais amostras que classe {minority_class}")
        print("✅ Aplicando augmentation para a classe minoritária...")

        X_minority = X_train[y_train == minority_class]
        y_minority = y_train[y_train == minority_class]
        X_majority = X_train[y_train == majority_class]
        y_majority = y_train[y_train == majority_class]

        n_to_generate = len(y_majority) - len(y_minority)

        datagen = ImageDataGenerator(
            rotation_range=20, width_shift_range=0.1, height_shift_range=0.1,
            zoom_range=0.2, horizontal_flip=True
        )

        aug_gen = datagen.flow(X_minority, y_minority, batch_size=1, shuffle=True)
        X_aug, y_aug = [], []
        for _ in range(n_to_generate):
            x_batch, y_batch = next(aug_gen)
            X_aug.append(x_batch[0])
            y_aug.append(y_batch[0])
        X_aug = np.array(X_aug)
        y_aug = np.array(y_aug)

        # Junta tudo
        X_train_balanced = np.concatenate([X_majority, X_minority, X_aug], axis=0)
        y_train_balanced = np.concatenate([y_majority, y_minority, y_aug], axis=0)

        # Embaralhar
        indices = np.arange(len(X_train_balanced))
        np.random.shuffle(indices)
        X_train_balanced = X_train_balanced[indices]
        y_train_balanced = y_train_balanced[indices]

        # Print final
        unique, counts = np.unique(y_train_balanced, return_counts=True)
        print("✅ Amostras pós-augmentation:")
        for label, count in zip(unique, counts):
            print(f"Classe {label}: {count} imagens")
    else:
        print("✅ Distribuição de classes aceitável, nenhum augmentation necessário.")
        X_train_balanced = X_train
        y_train_balanced = y_train

    # Geradores que entregam pequenas quantias de dados de cada vez para o treinamento
    train_datagen = ImageDataGenerator()
    val_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow(X_train_balanced, y_train_balanced, batch_size=8, shuffle=True)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=8, shuffle=False)

    # Treinamento
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[checkpoint],
        class_weight=class_weights,
        verbose=1
    )

    # SALVAMENTO DE PROBABILIDADES
    model.load_weights(checkpoint_path)

    y_pred_probs = model.predict(X_val, batch_size=8).flatten()

    # salvar probabilidades para ensemble
    y_test_probs = model.predict(X_test, batch_size=8).flatten()

    np.save(
        f"probs/{model_class.__name__}_fold{fold_id}_test70_probs.npy",
        y_test_probs
    )

    # Melhor limiar com base no F1 da curva PR, ao invés deum limiar tradicional sendo 0.5
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_pred_probs)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_threshold = thresholds[np.argmax(f1_scores)]
    print(f"🔍 Melhor threshold baseado em F1: {best_threshold:.4f}")
    y_pred_labels = (y_pred_probs >= best_threshold).astype(int)

    try:
        plot_analise_qualitativa(X_val, y_val, y_pred_labels, fold_id=fold_id, num_exemplos=4)
    except Exception as e:
        print(f"⚠️ Aviso: Não foi possível plotar a análise qualitativa no fold {fold_id}. Erro: {e}")

    # Métricas
    acc = accuracy_score(y_val, y_pred_labels)
    recall = recall_score(y_val, y_pred_labels)
    precision = precision_score(y_val, y_pred_labels)
    f1 = f1_score(y_val, y_pred_labels)
    cm = confusion_matrix(y_val, y_pred_labels)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc_roc = roc_auc_score(y_val, y_pred_probs)
    auc_pr = average_precision_score(y_val, y_pred_probs)

    # Cleanup
    del y_pred_probs, y_pred_labels
    K.clear_session()
    del model
    gc.collect()


    return {
        'accuracy': acc,
        'recall': recall,
        'precision': precision,
        'f1-score': f1,
        'specificity': specificity,
        'auc_roc': auc_roc,
        'auc_pr': auc_pr
    }

# Lista de EfficientNets a testar
modelos = {
     #'InceptionV3': InceptionV3,
      'DenseNet121': DenseNet121, #n
      #'ResNet50': ResNet50,
      #'ResNet101': ResNet101,
      #'MobileNetV2': MobileNetV2, #n
      #'EfficientNetB0': EfficientNetB0, #n
      #'EfficientNetB1': EfficientNetB1,
      #'EfficientNetB2': EfficientNetB2,
      #'EfficientNetB3': EfficientNetB3,
      #'EfficientNetB4': EfficientNetB4,
      #'VGG19': VGG19 #n
 }

np.save("probs/y_test-folds.npy", y_test)


FOLD_TO_RUN = 0 # <-- MUDE ISSO MANUALMENTE (0, 1, 2, 3, 4)
K_FOLDS = 5

from sklearn.model_selection import StratifiedKFold
import pandas as pd
import gc
from tensorflow.keras import backend as K

resultados = []

skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

for nome, modelo in modelos.items():
    print(f"\n🧠 Modelo: {nome}")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):

        if fold != FOLD_TO_RUN:
            continue  # 🔥 RODA APENAS O FOLD ESCOLHIDO

        print(f"\n🔁 Executando Fold {fold + 1}/{K_FOLDS}")

        # Limpeza pesada (ESSENCIAL)
        K.clear_session()
        gc.collect()

        X_train, X_val = X_all[train_idx], X_all[val_idx]
        y_train, y_val = y_all[train_idx], y_all[val_idx]

        resultado = evaluate_model(
            modelo,
            X_train, y_train,
            X_val, y_val,
            fold_id=fold,
            epochs=30
        )

        resultado['modelo'] = nome
        resultado['fold'] = fold + 1
        resultados.append(resultado)

        # Salva IMEDIATAMENTE
        df_fold = pd.DataFrame(resultados)
        output_path = f"Resultados_{nome}_Preprocess_fold_{fold + 1}.xlsx"
        #df_fold.to_excel(output_path, index=False)

        print(f"💾 Resultados salvos em: {output_path}")

        # Limpeza final
        del X_train, X_val, y_train, y_val
        gc.collect()

