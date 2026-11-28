import numpy as np
import pandas as pd
import os
import cv2
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score
from sklearn.metrics import precision_recall_curve
from tensorflow.keras.applications import (VGG16, Xception, DenseNet121, InceptionV3,
    ResNet50, ResNet101, ResNet152,
    EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3, EfficientNetB4,
    ConvNeXtSmall, InceptionResNetV2, EfficientNetV2B0
)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.losses import Loss
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score
)
import tensorflow as tf
import gc

def load_dataset(folder):
    images = []
    labels = []
    for label, classe in enumerate(['Normal', 'OSCC']):
        path = os.path.join(folder, classe)

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue  # pula imagens corrompidas ou inválidas
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)

def extract_selected_channels(images, canais):
    converted = []
    for img in images:
        img = cv2.resize(img, (224, 224))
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

# Melhor combinação de canais encontrada anteriormente
from google.colab import drive
drive.mount('/content/drive')

melhor_canais = ['rgb_r', 'rgb_g', 'rgb_b']


# Carregar dados separadamente
X_train, y_train = load_dataset('/content/drive/MyDrive/Dataset_Split/train')
X_val, y_val     = load_dataset('/content/drive/MyDrive/Dataset_Split/val')
X_test, y_test   = load_dataset('/content/drive/MyDrive/Dataset_Split/test')

# Aplicar extração dos melhores canais
X_train = extract_selected_channels(X_train, melhor_canais) / 255.0
X_val   = extract_selected_channels(X_val, melhor_canais) / 255.0
X_test  = extract_selected_channels(X_test, melhor_canais) / 255.0


# Focal Loss personalizada
class BinaryFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, class_weight=None, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        if class_weight is None:
            alpha = 0.25
        else:
            total = class_weight[0] + class_weight[1]
            alpha = class_weight[1] / total  # Normaliza
        self.alpha = tf.constant(alpha, dtype=tf.float32)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, K.epsilon(), 1. - K.epsilon())

        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        alpha_t = tf.where(K.equal(y_true, 1), self.alpha, 1. - self.alpha)

        return -K.mean(alpha_t * K.pow(1 - pt, self.gamma) * K.log(pt))


# 1. F1 métrica compatível com Keras

def f1_metric(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)  # Added this line to cast y_true to float32
    y_pred_binary = K.round(y_pred)
    tp = K.sum(K.cast(y_true * y_pred_binary, 'float'), axis=0)
    fp = K.sum(K.cast((1 - y_true) * y_pred_binary, 'float'), axis=0)
    fn = K.sum(K.cast(y_true * (1 - y_pred_binary), 'float'), axis=0)

    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())
    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return K.mean(f1)


def build_model(model_class, input_shape, class_weights=None):
    # Calcula alpha com base nos class_weights fornecidos (para focal loss)
    if class_weights is not None:
        total = class_weights[0] + class_weights[1]
        alpha = class_weights[1] / total  # peso da classe positiva
    else:
        alpha = 0.25  # valor padrão

    base_model = model_class(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))

    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))  # saída binária

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=BinaryFocalLoss(gamma=2.0, class_weight=class_weights),
        metrics=['accuracy', f1_metric]
    )

    del base_model
    return model

# Lista de EfficientNets a testar
modelos = {
     #'InceptionV3': InceptionV3,
      #'ResNet50': ResNet50,
      'ResNet101': ResNet101,
      'EfficientNetB1': EfficientNetB1,
      #'EfficientNetB2': EfficientNetB2,
      #'EfficientNetB3': EfficientNetB3,
      #'EfficientNetB4': EfficientNetB4
 }

# # Avaliação
resultados = []
for i, (nome, modelo) in enumerate(modelos.items()):
     print(f"🔍 Treinando e avaliando {nome}...")
     resultado = evaluate_model(
         modelo,
         X_train, y_train,
         X_val, y_val,
         X_test, y_test,
         i  # índice usado para nomear os arquivos dos pesos
     )
     resultado['modelo'] = nome
     resultados.append(resultado)

# # Gerar DataFrame final
df_resultados = pd.DataFrame(resultados)
print(df_resultados)




