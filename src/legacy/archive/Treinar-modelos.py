# train_models.py
import os, gc, cv2
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import (
    VGG19, ResNet50, EfficientNetB3
)
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# ================= CONFIG =================
IMG_SIZE = (224, 224)
BATCH_SIZE = 4
EPOCHS = 10
LR = 1e-4

MODELS = {
    "VGG19": VGG19,
    "ResNet50": ResNet50,
    "EfficientNetB3": EfficientNetB3
}

# ============== GPU SAFE ==================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# ============== DATA ======================
def load_dataset(path):
    X, y = [], []
    for label, cls in enumerate(["Normal", "N_Normal"]):
        cls_path = os.path.join(path, cls)
        for img in os.listdir(cls_path):
            img = cv2.imread(os.path.join(cls_path, img))
            img = cv2.resize(img, IMG_SIZE)
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)

def preprocess(X):
    return X.astype("float32") / 255.0

# ============== MODEL =====================
def build_model(base_class, input_shape):
    base = base_class(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )
    for layer in base.layers:
        layer.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    out = Dense(1, activation="sigmoid")(x)

    model = Model(base.input, out)
    model.compile(
        optimizer=Adam(LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ============== TRAIN =====================
os.makedirs("weights", exist_ok=True)

X_train, y_train = load_dataset("Dataset_Split/train")
X_val, y_val = load_dataset("Dataset_Split/val")

X_train = preprocess(X_train)
X_val = preprocess(X_val)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights))

for name, base_class in MODELS.items():
    print(f"\n🚀 Treinando {name}")

    model = build_model(base_class, X_train.shape[1:])

    ckpt = ModelCheckpoint(
        f"weights/{name}.weights.h5",
        save_best_only=True,
        save_weights_only=True,
        monitor="val_loss"
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[ckpt]
    )

    del model
    tf.keras.backend.clear_session()
    gc.collect()
