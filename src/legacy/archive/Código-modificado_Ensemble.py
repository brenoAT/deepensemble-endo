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

#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

#Retorna dois objetos numpy contando a lista das imagens e a lista da classificação da classe dessas imagens
def load_dataset(folder):
    images = []
    labels = []#Classe 0 ou 1
    for label, classe in enumerate(['Normal', 'N_Normal']):
        path = os.path.join(folder, classe)#pasta/Normal ou pasta/OSCC

        #Lista os arquivos da pasta
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)#Transforma os arquivos em caminhos com as pastas
            img = cv2.imread(img_path)
            if img is None:
                continue  # pula imagens corrompidas ou inválidas
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)#Transforma as listas no formato de numpy

#Facilita os experimentos com determinadas combinações de canais, retornando um array com todas a informações para uma CNN
def extract_selected_channels(images, canais):#Preferência dos canais que desejo extrair
    converted = []#Imagens resultantes
    for img in images:
        chans = []#Apenas os canais selecionados
        if 'rgb_r' in canais: chans.append(img[:, :, 0])
        if 'rgb_g' in canais: chans.append(img[:, :, 1])
        if 'rgb_b' in canais: chans.append(img[:, :, 2])
        if any(c in canais for c in ['hsv_h', 'hsv_s', 'hsv_v']):#Se algum canal do hsv for solicitado
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            if 'hsv_h' in canais: chans.append(hsv[:, :, 0])
            if 'hsv_s' in canais: chans.append(hsv[:, :, 1])
            if 'hsv_v' in canais: chans.append(hsv[:, :, 2])
        if any(c in canais for c in ['luv_l', 'luv_u', 'luv_v']):
            luv = cv2.cvtColor(img, cv2.COLOR_RGB2LUV)
            if 'luv_l' in canais: chans.append(luv[:, :, 0])
            if 'luv_u' in canais: chans.append(luv[:, :, 1])
            if 'luv_v' in canais: chans.append(luv[:, :, 2])
        #temos a junção dos canais numa matriz, onde uma mesma imagem vai ter várias representações de canais determinados
        merged = np.stack(chans, axis=-1)
        converted.append(merged)#Esse array vai ser 3d, já que temos o valor de pixel de uma imagem(2d) e a outra informação e o seu devido canal
    return np.array(converted)

# Melhor combinação de canais encontrada anteriormente
melhor_canais = ['rgb_r', 'rgb_g', 'rgb_b']


# Carregar dados separadamente
X_train, y_train = load_dataset('Dataset_Split/train')
X_val, y_val     = load_dataset('Dataset_Split/val')
X_test, y_test   = load_dataset('Dataset_Split/test')

# Aplicar extração dos melhores canais, Normaliza-se os dados para entre número entre 0 e 1
X_train = extract_selected_channels(X_train, melhor_canais) / 255.0
X_val   = extract_selected_channels(X_val, melhor_canais) / 255.0
X_test  = extract_selected_channels(X_test, melhor_canais) / 255.0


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

def evaluate_model(model_class, X_train, y_train, X_val, y_val, X_test, y_test, nome, epochs=10):
    # Calcular pesos das classes, com ênfase em classes minoritárias
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    class_weights = dict(zip(np.unique(y_train), class_weights))

    # Construir modelo
    model = build_model(model_class, X_train.shape[1:], class_weights)

    # Checkpoint do melhor modelo
    checkpoint_path = f"best_model_weights_{nome}.weights.h5"

    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,  # ✅ agora bate
        monitor="val_loss",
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
    if ratio >= 2.0:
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

    train_generator = train_datagen.flow(X_train_balanced, y_train_balanced, batch_size=16, shuffle=True)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=16, shuffle=False)

    # Treinamento
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[checkpoint],
        class_weight=class_weights,
        verbose=1
    )

    # Predição
    model.load_weights(checkpoint_path)
    y_pred_probs = model.predict(X_val).flatten()

    # Melhor limiar com base no F1 da curva PR, ao invés deum limiar tradicional sendo 0.5
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_pred_probs)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_threshold = thresholds[np.argmax(f1_scores)]
    print(f"🔍 Melhor threshold baseado em F1: {best_threshold:.4f}")
    y_pred_labels = (y_pred_probs >= best_threshold).astype(int)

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
    del X_train, y_train, X_val, y_val, X_test, y_test, y_pred_labels
    K.clear_session()
    del model
    gc.collect()
    del history
    tf.keras.backend.clear_session()
    gc.collect()

    return {
        'accuracy': acc,
        'recall': recall,
        'precision': precision,
        'f1-score': f1,
        'specificity': specificity,
        'auc_roc': auc_roc,
        'auc_pr': auc_pr,
        'val_probs': y_pred_probs,
        'best_threshold': best_threshold
    
    }

def ensemble_predictions(
    probs_list,
    method="soft",
    weights=None,
    threshold=0.5
):
    """
    probs_list : list of np.array
        Lista de probabilidades dos modelos (shape: [N])
    method : str
        'hard', 'soft', 'weighted_soft'
    weights : list or None
        Pesos para weighted soft voting (ex: [0.5, 0.3, 0.2])
    threshold : float
        Limiar de decisão
    """

    probs = np.vstack(probs_list)  # shape: (n_models, N)

    if method == "hard":
        # binariza cada modelo
        binary_preds = (probs >= threshold).astype(int)
        # votação majoritária
        final_preds = np.round(binary_preds.mean(axis=0))

        return final_preds.astype(int), None

    elif method == "soft":
        final_probs = probs.mean(axis=0)
        final_preds = (final_probs >= threshold).astype(int)

        return final_preds, final_probs

    elif method == "weighted_soft":
        if weights is None:
            raise ValueError("Pesos devem ser fornecidos para weighted_soft")

        weights = np.array(weights).reshape(-1, 1)
        final_probs = np.sum(weights * probs, axis=0)
        final_preds = (final_probs >= threshold).astype(int)

        return final_preds, final_probs

    else:
        raise ValueError("Método inválido: escolha 'hard', 'soft' ou 'weighted_soft'")



modelos_ensemble = {
    # 'InceptionV3': InceptionV3,
    # 'DenseNet121': DenseNet121, #n
     'ResNet50': ResNet50,
    # 'ResNet101': ResNet101,
    # 'MobileNetV2': MobileNetV2, #n
    # 'EfficientNetB0': EfficientNetB0, #n
    # 'EfficientNetB1': EfficientNetB1,
    # 'EfficientNetB2': EfficientNetB2,
     'EfficientNetB3': EfficientNetB3,
    # 'EfficientNetB4': EfficientNetB4,
    'VGG19': VGG19  # n
}

resultados = []
probs_val = []
probs_ensemble = []
thresholds = []
pesos = []

for i, (nome, modelo) in enumerate(modelos_ensemble.items()):
    print(f"🔍 Treinando e avaliando {nome}...")

    resultado = evaluate_model(
        modelo,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        nome
    )
    model = build_model(modelo, X_train.shape[1:])
    resultados.append(resultado)
    probs_ensemble.append(resultado["val_probs"])
    p_val = model.predict(X_val).flatten()
    probs_val.append(p_val)
    thresholds.append(resultado["best_threshold"])
    pesos.append(resultado["f1-score"])

    del model
    K.clear_session()
    gc.collect()

best_threshold_ensemble = np.mean(thresholds)



y_ens, _ = ensemble_predictions(
    probs_val,
    method="hard",
    threshold=best_threshold_ensemble
)

acc = accuracy_score(y_val, y_ens)
recall = recall_score(y_val, y_ens)
precision = precision_score(y_val, y_ens)
f1 = f1_score(y_val, y_ens)
cm = confusion_matrix(y_val, y_ens)

print("📊 Ensemble results:")
print(f"Acurácia: {acc:.4f}")
print(f"Recall (Sensibilidade): {recall:.4f}")
print(f"Precisão: {precision:.4f}")
print(f"F1-score: {f1:.4f}")
print("Matriz de confusão:")
print(cm)
