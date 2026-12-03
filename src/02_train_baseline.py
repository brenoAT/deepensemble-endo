"""Tabela 1 — hold-out 80/20 com 11 CNNs, 224×224 (Seção 2.2).

Corpo copiado do script original da pesquisa (`Código_inicial-modificado.py`,
não versionado) sem reescrita de algoritmo: Focal Loss, F1-métrica, augmentation, checkpoint
por `val_loss`, melhor limiar pela curva PR e métricas seguem idênticos.
Apenas imports, caminhos e parâmetros hardcoded foram adaptados para
argparse/paths relativos ao repositório.

PRÉ-REQUISITO: rodar `python -m src.01_split_dataset` antes. `Dataset/` e
`Dataset_Split/` NÃO são versionados (ver `data/README_data.md`); o usuário
deve fornecer os dados localmente. Requer TensorFlow e GPU para treinar.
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
    EPOCHS_BASELINE,
    RESULTS_DIR,
    WEIGHTS_DIR,
)


# Lista ativa no original (uma por execução); todas as 11 da Tabela 1 são
# expostas via --models para reproduzir a Tabela 1 completa.
MODEL_CLASSES = {
    'DenseNet121': DenseNet121,
    'ResNet50': ResNet50,
    'ResNet101': ResNet101,
    'InceptionV3': InceptionV3,
    'MobileNetV2': MobileNetV2,
    'EfficientNetB0': EfficientNetB0,
    'EfficientNetB1': EfficientNetB1,
    'EfficientNetB2': EfficientNetB2,
    'EfficientNetB3': EfficientNetB3,
    'EfficientNetB4': EfficientNetB4,
    'VGG19': VGG19,
}

# Melhor combinação de canais encontrada anteriormente
melhor_canais = ['rgb_r', 'rgb_g', 'rgb_b']


# Retorna dois objetos numpy contando a lista das imagens e a lista da classificação da classe dessas imagens
def load_dataset(folder, img_size=224):
    images = []
    labels = []  # Classe 0 ou 1
    for label, classe in enumerate(['Normal', 'N_Normal']):
        path = os.path.join(folder, classe)  # pasta/Normal ou pasta/OSCC

        # Lista os arquivos da pasta
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)  # Transforma os arquivos em caminhos com as pastas
            img = cv2.imread(img_path)
            if img is None:
                continue  # pula imagens corrompidas ou inválidas
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)  # Transforma as listas no formato de numpy


# Facilita os experimentos com determinadas combinações de canais, retornando um array com todas a informações para uma CNN
def extract_selected_channels(images, canais):  # Preferência dos canais que desejo extrair
    converted = []  # Imagens resultantes
    for img in images:
        chans = []  # Apenas os canais selecionados
        if 'rgb_r' in canais:
            chans.append(img[:, :, 0])
        if 'rgb_g' in canais:
            chans.append(img[:, :, 1])
        if 'rgb_b' in canais:
            chans.append(img[:, :, 2])
        if any(c in canais for c in ['hsv_h', 'hsv_s', 'hsv_v']):  # Se algum canal do hsv for solicitado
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
        # junção dos canais numa matriz
        merged = np.stack(chans, axis=-1)
        converted.append(merged)
    return np.array(converted)


# Focal Loss personalizada: diminui o peso dos exemplos fáceis e aumenta o dos difíceis.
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


# F1 métrica compatível com Keras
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


# Cria um modelo baseado em transfer learning, com os modelos pré-treinados.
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


# Engloba todo o ciclo de vida do treinamento
def evaluate_model(model_class, X_train, y_train, X_val, y_val, X_test, y_test, nome,
                   epochs=10, weights_dir=None):
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    class_weights = dict(zip(np.unique(y_train), class_weights))

    model = build_model(model_class, X_train.shape[1:], class_weights)

    checkpoint_path = str(Path(weights_dir) / f"best_model_weights_{nome}.weights.h5")
    Path(weights_dir).mkdir(parents=True, exist_ok=True)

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

    train_generator = train_datagen.flow(X_train_balanced, y_train_balanced, batch_size=16, shuffle=True)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=16, shuffle=False)

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[checkpoint],
        class_weight=class_weights,
        verbose=1
    )

    model.load_weights(checkpoint_path)
    y_pred_probs = model.predict(X_val).flatten()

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

    del X_train, y_train, X_val, y_val, X_test, y_test, y_pred_probs, y_pred_labels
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
        description="Tabela 1 - hold-out 80/20, 11 CNNs, 224x224 (Seção 2.2)."
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DATASET_SPLIT_DIR),
        help="Diretório base do split (precisa de train/, val/, test/). Rode 01_ antes.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS_BASELINE, help="Épocas (original: 10)")
    parser.add_argument("--img-size", type=int, default=224, help="Tamanho da imagem (original: 224)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_CLASSES),
        choices=list(MODEL_CLASSES),
        help="CNNs a treinar (padrão: as 11 da Tabela 1)",
    )
    parser.add_argument(
        "--weights-dir",
        default=str(WEIGHTS_DIR),
        help="Diretório dos checkpoints .weights.h5",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "tabela1_holdout_11cnns.xlsx"),
        help="XLSX consolidado da Tabela 1",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Diretório dos XLSX por modelo (Dataset-endoscopy-{nome}.xlsx)",
    )
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Carregar dados separadamente
    X_train, y_train = load_dataset(dataset_dir / 'train', img_size=args.img_size)
    X_val, y_val = load_dataset(dataset_dir / 'val', img_size=args.img_size)
    X_test, y_test = load_dataset(dataset_dir / 'test', img_size=args.img_size)

    # Aplicar extração dos melhores canais e normalização
    X_train = extract_selected_channels(X_train, melhor_canais) / 255.0
    X_val = extract_selected_channels(X_val, melhor_canais) / 255.0
    X_test = extract_selected_channels(X_test, melhor_canais) / 255.0

    # Avaliação
    resultados = []
    for i, nome in enumerate(args.models):
        modelo = MODEL_CLASSES[nome]
        print(f"🔍 Treinando e avaliando {nome}...")
        resultado = evaluate_model(
            modelo,
            X_train, y_train,
            X_val, y_val,
            X_test, y_test,
            i,  # índice usado para nomear os arquivos dos pesos (como no original)
            epochs=args.epochs,
            weights_dir=args.weights_dir,
        )
        resultado['modelo'] = nome
        resultados.append(resultado)
        df_resultados = pd.DataFrame(resultados)
        print(df_resultados)
        df_resultados.to_excel(results_dir / f'Dataset-endoscopy-{nome}.xlsx', index=False)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resultados).to_excel(out, index=False)
    print(f"[OK] Tabela 1 salva em: {out}")


if __name__ == "__main__":
    main()
