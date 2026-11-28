# predict_probs.py
import os, gc, cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import (VGG16, VGG19, Xception, DenseNet121, InceptionV3,
    ResNet50, ResNet101, ResNet152,
    EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3, EfficientNetB4,
    ConvNeXtSmall, InceptionResNetV2, EfficientNetV2B0, MobileNetV2
)
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
# =========================================================
# predict_probs.py
# Gera probabilidades de validação para ensemble (soft voting)
# TOTALMENTE compatível com o código de treino
# =========================================================


from tensorflow.keras.applications import (
    DenseNet121, ResNet50, InceptionV3
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input
)

# =========================================================
# CONFIGURAÇÕES
# =========================================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 8

MODELS = {
    "DenseNet121": DenseNet121,
    "ResNet50": ResNet50,
    "InceptionV3": InceptionV3
}

# =========================================================
# GPU SAFE
# =========================================================
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# =========================================================
# DATASET
# =========================================================
def load_dataset(folder):
    images, labels = [], []

    for label, classe in enumerate(["Normal", "N_Normal"]):
        path = os.path.join(folder, classe)

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)

            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 🔑 IGUAL AO TREINO
            img = cv2.resize(img, IMG_SIZE)

            images.append(img)
            labels.append(label)

    return np.array(images), np.array(labels)

def preprocess(X):
    return X.astype("float32") / 255.0

# =========================================================
# MODELO — IDÊNTICO AO TREINO
# =========================================================
def build_model(model_class, input_shape):
    base_model = model_class(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=input_shape)
    )

    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation="relu"))   # 🔑 EXISTE NO TREINO
    model.add(Dropout(0.3))                    # 🔑 EXISTE NO TREINO
    model.add(Dense(1, activation="sigmoid"))

    return model

# =========================================================
# EXECUÇÃO
# =========================================================
os.makedirs("probs", exist_ok=True)

# Carregar validação
X_val, y_val = load_dataset("Dataset_Split/val")
X_val = preprocess(X_val)

# Salva rótulos reais
np.save("probs/y_val.npy", y_val)

# =========================================================
# LOOP DE PREDIÇÃO
# =========================================================
for name, model_class in MODELS.items():
    print(f"🔍 Gerando probabilidades: {name}")

    model = build_model(model_class, X_val.shape[1:])

    # 🔑 Build real do grafo (OBRIGATÓRIO)
    _ = model(tf.zeros((1, *X_val.shape[1:])))

    # Carregar pesos treinados
    model.load_weights(f"weights/{name}.weights.h5")

    # Predição
    probs = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=1
    ).flatten()

    # Salvar probabilidades
    np.save(f"probs/{name}_val_probs.npy", probs)

    # Cleanup pesado
    del model
    tf.keras.backend.clear_session()
    gc.collect()

print("\n✅ Probabilidades salvas com sucesso!")
