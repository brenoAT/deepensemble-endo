"""Tabela 2 — StratifiedKFold k=5, top-5, 224×224 (Seção 2.4/Algoritmo 1).

Corpo copiado do script original da pesquisa (`Código-k-fold.py`, não
versionado) sem reescrita de algoritmo: Focal Loss, F1-métrica, augmentation,
checkpoint por `val_loss`,
limiar ótimo, métricas e salvamento de probabilidades seguem idênticos.
Apenas imports, caminhos e parâmetros hardcoded foram adaptados para
argparse/paths relativos ao repositório (o original usava `Dataset_Split-T-T`,
ausente no snapshot; aqui usa `DATASET_SPLIT_DIR` de configs).

PRÉ-REQUISITO: rodar `python -m src.01_split_dataset` antes. `Dataset/` e
`Dataset_Split/` NÃO são versionados (ver `data/README_data.md`). Requer
TensorFlow e GPU; o original treinava um modelo/fold por vez (FOLD_TO_RUN=4).
O conjunto de teste é `val/` + `test/` (20% do dataset), reproduzindo as
probabilidades versionadas em `probs/` (800 amostras).
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import backend as K
from tensorflow.keras.applications import (
    DenseNet121,
    EfficientNetB0,
    EfficientNetB1,
    EfficientNetB2,
    EfficientNetB3,
    EfficientNetB4,
    InceptionV3,
    MobileNetV2,
    ResNet50,
    ResNet101,
    VGG19,
)
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from configs.experiment_config import (
    DATASET_SPLIT_DIR,
    EPOCHS_KFOLD,
    PROBS_DIR,
    TOP5_CNNS,
    WEIGHTS_DIR,
)


# Modelos presentes no original (um por execução); --models permite o top-5 completo.
MODEL_CLASSES = {
    'InceptionV3': InceptionV3,
    'DenseNet121': DenseNet121,
    'ResNet50': ResNet50,
    'ResNet101': ResNet101,
    'MobileNetV2': MobileNetV2,
    'EfficientNetB0': EfficientNetB0,
    'EfficientNetB1': EfficientNetB1,
    'EfficientNetB2': EfficientNetB2,
    'EfficientNetB3': EfficientNetB3,
    'EfficientNetB4': EfficientNetB4,
    'VGG19': VGG19,
}

melhor_canais = ['rgb_r', 'rgb_g', 'rgb_b']


def load_dataset(folder, img_size=224):
    images = []
    labels = []  # Classe 0 ou 1
    for label, classe in enumerate(['Normal', 'N_Normal']):
        path = os.path.join(folder, classe)

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue  # pula imagens corrompidas ou inválidas
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)


def extract_selected_channels(images, canais):
    converted = []
    for img in images:
        chans = []
        if 'rgb_r' in canais:
            chans.append(img[:, :, 0])
        if 'rgb_g' in canais:
            chans.append(img[:, :, 1])
        if 'rgb_b' in canais:
            chans.append(img[:, :, 2])
        if any(c in canais for c in ['hsv_h', 'hsv_s', 'hsv_v']):
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            if 'hsv_h' in canais:
                chans.append(hsv[:, :, 0])
            if 'hsv_s' in canais:
                chans.append(hsv[:, :, 1])
            if 'hsv_v' in canais:
                chans.append(hsv[:, :, 2])
        if any(c in canais for c in ['luv_l', 'luv_u', 'luv_v']):
            luv = cv2.cvtColor(img, cv2.COLOR_RGB2LUV)
            if 'luv_l' in canais:
                chans.append(luv[:, :, 0])
            if 'luv_u' in canais:
                chans.append(luv[:, :, 1])
            if 'luv_v' in canais:
                chans.append(luv[:, :, 2])
        merged = np.stack(chans, axis=-1)
        converted.append(merged)
    return np.array(converted)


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


def f1_metric(y_true, y_pred):
    y_true = K.cast(y_true, 'float32')

    y_pred_binary = K.cast(y_pred > 0.5, 'float32')

    tp = K.sum(y_true * y_pred_binary)
    fp = K.sum((1 - y_true) * y_pred_binary)
    fn = K.sum(y_true * (1 - y_pred_binary))

    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())

    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return f1


def build_model(model_class, input_shape, class_weights=None):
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
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=BinaryFocalLoss(gamma=2.0, class_weight=class_weights),
        metrics=['accuracy', f1_metric]
    )

    del base_model
    return model


def evaluate_model(model_class, X_train, y_train, X_val, y_val, X_test, y_test,
                   fold_id, epochs=30, weights_dir=None, probs_dir=None):
    K.clear_session()
    gc.collect()

    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    class_weights = dict(zip(np.unique(y_train), class_weights))

    model = build_model(model_class, X_train.shape[1:], class_weights)

    Path(weights_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = str(Path(weights_dir) / f"{model_class.__name__}_fold{fold_id}.weights.h5")

    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )

    class_counts = np.bincount(y_train)
    minority_class = np.argmin(class_counts)
    majority_class = np.argmax(class_counts)
    ratio = class_counts[majority_class] / class_counts[minority_class]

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

        X_train_balanced = np.concatenate([X_majority, X_minority, X_aug], axis=0)
        y_train_balanced = np.concatenate([y_majority, y_minority, y_aug], axis=0)

        indices = np.arange(len(X_train_balanced))
        np.random.shuffle(indices)
        X_train_balanced = X_train_balanced[indices]
        y_train_balanced = y_train_balanced[indices]

        unique, counts = np.unique(y_train_balanced, return_counts=True)
        print("✅ Amostras pós-augmentation:")
        for label, count in zip(unique, counts):
            print(f"Classe {label}: {count} imagens")
    else:
        print("✅ Distribuição de classes aceitável, nenhum augmentation necessário.")
        X_train_balanced = X_train
        y_train_balanced = y_train

    train_datagen = ImageDataGenerator()
    val_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow(X_train_balanced, y_train_balanced, batch_size=8, shuffle=True)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=8, shuffle=False)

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
        Path(probs_dir) / f"{model_class.__name__}_fold{fold_id}_test70_probs.npy",
        y_test_probs
    )

    precisions, recalls, thresholds = precision_recall_curve(y_val, y_pred_probs)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_threshold = thresholds[np.argmax(f1_scores)]
    print(f"🔍 Melhor threshold baseado em F1: {best_threshold:.4f}")
    y_pred_labels = (y_pred_probs >= best_threshold).astype(int)

    acc = accuracy_score(y_val, y_pred_labels)
    recall = recall_score(y_val, y_pred_labels)
    precision = precision_score(y_val, y_pred_labels)
    f1 = f1_score(y_val, y_pred_labels)
    cm = confusion_matrix(y_val, y_pred_labels)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc_roc = roc_auc_score(y_val, y_pred_probs)
    auc_pr = average_precision_score(y_val, y_pred_probs)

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Tabela 2 - StratifiedKFold k=5, top-5, 224x224 (Seção 2.4)."
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DATASET_SPLIT_DIR),
        help="Diretório base do split (train/, val/ e test/). Rode 01_ antes.",
    )
    parser.add_argument("--k", type=int, default=5, help="Número de folds (original: 5)")
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Executa apenas este fold (1..k). Original tinha FOLD_TO_RUN=4; padrão: todos",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS_KFOLD, help="Épocas (original: 30)")
    parser.add_argument("--img-size", type=int, default=224, help="Tamanho da imagem (original: 224)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(TOP5_CNNS),
        choices=list(MODEL_CLASSES),
        help="Modelos a avaliar (padrão: top-5 da Tabela 1)",
    )
    parser.add_argument("--weights-dir", default=str(WEIGHTS_DIR), help="Diretório dos checkpoints")
    parser.add_argument("--probs-dir", default=str(PROBS_DIR), help="Diretório das probabilidades .npy")
    parser.add_argument("--folds-dir", default=".", help="Diretório dos XLSX de fold (lido por 04_)")
    args = parser.parse_args(argv)

    probs_dir = Path(args.probs_dir)
    probs_dir.mkdir(parents=True, exist_ok=True)

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    # K-Fold sobre train; avaliação no hold-out de 20% = val + test.
    # Caminho original: Dataset_Split-T-T/train e Dataset_Split-T-T/test
    X_all, y_all = load_dataset(Path(args.dataset_dir) / 'train', img_size=args.img_size)
    X_val, y_val = load_dataset(Path(args.dataset_dir) / 'val', img_size=args.img_size)
    X_test, y_test = load_dataset(Path(args.dataset_dir) / 'test', img_size=args.img_size)
    X_test = np.concatenate([X_val, X_test], axis=0)
    y_test = np.concatenate([y_val, y_test], axis=0)

    X_all = extract_selected_channels(X_all, melhor_canais) / 255.0
    X_test = extract_selected_channels(X_test, melhor_canais) / 255.0

    np.save(probs_dir / "y_test-folds.npy", y_test)

    resultados = []
    skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=42)

    for nome in args.models:
        modelo = MODEL_CLASSES[nome]
        print(f"\n🧠 Modelo: {nome}")

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
            if args.fold is not None and (fold + 1) != args.fold:
                continue

            print(f"\n🔁 Executando Fold {fold + 1}/{args.k}")

            K.clear_session()
            gc.collect()

            X_train, X_val = X_all[train_idx], X_all[val_idx]
            y_train, y_val = y_all[train_idx], y_all[val_idx]

            resultado = evaluate_model(
                modelo,
                X_train, y_train,
                X_val, y_val,
                X_test, y_test,
                fold_id=fold,
                epochs=args.epochs,
                weights_dir=args.weights_dir,
                probs_dir=probs_dir,
            )

            resultado['modelo'] = nome
            resultado['fold'] = fold + 1
            resultados.append(resultado)

            df_fold = pd.DataFrame(resultados)
            output_path = Path(args.folds_dir) / f"Resultados_{nome}_fold_Augmentation{fold + 1}.xlsx"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df_fold.to_excel(output_path, index=False)

            print(f"💾 Resultados salvos em: {output_path}")

            del X_train, X_val, y_train, y_val
            gc.collect()


if __name__ == "__main__":
    main()
