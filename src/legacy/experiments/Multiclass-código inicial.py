import numpy as np
import pandas as pd
import os
import cv2
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import label_binarize

from tensorflow.keras.applications import (
    VGG16, VGG19, Xception, DenseNet121, InceptionV3,
    ResNet50, ResNet101, ResNet152,
    EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3, EfficientNetB4,
    ConvNeXtSmall, InceptionResNetV2, EfficientNetV2B0, MobileNetV2
)

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras import backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
import gc

# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# 1. DEFINIÇÃO DAS CLASSES GASTROINTESTINAIS
CLASSES = [
    'esophagitis',
    'dyed-resection-margins',
    'polyps',
    'dyed-lifted-polyps',
    'ulcerative-colitis'
]

def extract_selected_channels(images, canais):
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


# =====================================================================
# NOVA FUNÇÃO DE LOAD COM AVISOS DE ERRO
# =====================================================================
def load_dataset(folder):
    images = []
    labels = []

    # Trava de segurança 1: Verifica se a pasta mãe existe
    if not os.path.exists(folder):
        print(f"❌ ERRO CRÍTICO: A pasta '{folder}' não foi encontrada no seu computador!")
        print(f"   O Python está procurando neste diretório atual: {os.getcwd()}")
        return np.array(images), np.array(labels)

    for label, classe in enumerate(CLASSES):
        path = os.path.join(folder, classe)

        # Trava de segurança 2: Verifica se a subpasta da doença existe
        if not os.path.exists(path):
            print(f"⚠️ AVISO: A subpasta '{path}' não existe. Pulando...")
            continue

        imagens_na_pasta = os.listdir(path)
        if len(imagens_na_pasta) == 0:
            print(f"⚠️ AVISO: A pasta '{path}' está vazia!")

        for img_name in imagens_na_pasta:
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            images.append(img)
            labels.append(label)

    return np.array(images), np.array(labels)


melhor_canais = ['rgb_r', 'rgb_g', 'rgb_b']

print("\nCarregando datasets (Fase 1 de 2)...")
# Usando caminhos absolutos para garantir (Atualize com o caminho real do seu PC se necessário)
base_dir = 'meu_dataset_gastro'

X_train, y_train = load_dataset(os.path.join(base_dir, 'train'))
X_val, y_val = load_dataset(os.path.join(base_dir, 'val'))
X_test, y_test = load_dataset(os.path.join(base_dir, 'test'))

# Trava de segurança 3: Para o código imediatamente se o treino estiver vazio
if X_train.shape[0] == 0:
    raise ValueError(
        "🚨 O carregamento falhou. Nenhuma imagem foi carregada para o Treino. Verifique os caminhos das pastas!")

print(f"✅ Imagens carregadas com sucesso!")
print(f"   Treino: {X_train.shape} | Validação: {X_val.shape} | Teste: {X_test.shape}")

print("\nExtraindo canais e normalizando (Fase 2 de 2)...")
X_train = extract_selected_channels(X_train, melhor_canais) / 255.0
X_val = extract_selected_channels(X_val, melhor_canais) / 255.0
X_test = extract_selected_channels(X_test, melhor_canais) / 255.0

print(f"✅ Dados prontos para a Rede Neural!")
print(f"   Shape final do Treino: {X_train.shape}")

import tensorflow as tf
from tensorflow.keras import backend as K


class SparseMulticlassFocalLoss(tf.keras.losses.Loss):  # Cria uma classe customizada
    # Métdo construtor, onde quanto maior o gamma maior o foco em exemplos difíceis
    def __init__(self, gamma=2.0, class_weight=None, num_classes=5, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.num_classes = num_classes

        # Caso não tenha informado o peso, o Alpha é neutro (1.0 para todas as classes).
        if class_weight is None:
            alpha = [1.0] * num_classes
        else:
            # Extrai os pesos do dicionário, soma todos e normaliza para cada classe
            pesos = [class_weight[i] for i in range(num_classes)]
            total = sum(pesos)
            alpha = [p / total for p in pesos]  # Normaliza

        # Transforma a lista de alphas em um tensor constante
        self.alpha = tf.constant(alpha, dtype=tf.float32)

    # Onde a função de perda é realmente definida
    def call(self, y_true, y_pred):
        # Garante que os y verdadeiros sejam inteiros para podermos usar o One-Hot Encoding
        y_true = tf.cast(y_true, tf.int32)

        # Transforma o inteiro (ex: 2) em um vetor One-Hot (ex: [0, 0, 1, 0, 0])
        # Isso facilita multiplicar pelas probabilidades do y_pred
        y_true_one_hot = tf.one_hot(tf.squeeze(y_true), depth=self.num_classes)
        y_true_one_hot = tf.cast(y_true_one_hot, tf.float32)

        # Evita log(0) limitando as predições a um valor minúsculo
        y_pred = K.clip(y_pred, K.epsilon(), 1. - K.epsilon())

        # Define pt: a probabilidade da previsão estar correta
        # Multiplica o One-Hot pelo predito e soma, isolando apenas a probabilidade da classe real
        pt = tf.reduce_sum(y_true_one_hot * y_pred, axis=-1)

        # Aplica o peso (Alpha) para a classe específica da imagem
        alpha_t = tf.reduce_sum(y_true_one_hot * self.alpha, axis=-1)

        # Retorna com a fórmula de perda Focal (idêntica à sua binária)
        return -K.mean(alpha_t * K.pow(1. - pt, self.gamma) * K.log(pt))

def build_model(model_class, input_shape, class_weights=None):
    # Carrega o modelo pré-treinado
    base_model = model_class(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))

    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))

    # 5 Neurônios e ativação Softmax para Multiclasse
    model.add(Dense(len(CLASSES), activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        # Agora o Python sabe o que é a variável class_weights
        loss=SparseMulticlassFocalLoss(gamma=2.0, class_weight=class_weights, num_classes=len(CLASSES)),
        metrics=['accuracy']
    )

    return model


# Adicionado o parâmetro 'nome' para receber 'InceptionV3', 'VGG19', etc.
def evaluate_model(model_class, X_train, y_train, X_val, y_val, X_test, y_test, nome, epochs=10):
    # Limpeza pesada inicial
    K.clear_session()
    gc.collect()

    # 1. Cálculo de pesos usando sklearn
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = dict(zip(np.unique(y_train), class_weights_array))

    print("\n⚖️ Pesos balanceados calculados:")
    for c, w in class_weights.items():
        print(f"Classe {CLASSES[c]}: Peso {w:.4f}")

    # 2. Construir modelo
    model = build_model(model_class, X_train.shape[1:], class_weights)

    # 3. Checkpoint do melhor modelo
    os.makedirs("weights", exist_ok=True)
    checkpoint_path = f"weights/{nome}_multiclass.weights.h5"

    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_accuracy',
        mode="max",
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )

    # 4. Augmentation Multiclasse (CORRIGIDO PARA EVITAR ERRO DE DIMENSÃO 4D)
    class_counts = np.bincount(y_train)
    majority_class = np.argmax(class_counts)
    max_count = class_counts[majority_class]

    datagen = ImageDataGenerator(
        rotation_range=20, width_shift_range=0.1, height_shift_range=0.1,
        zoom_range=0.2, horizontal_flip=True
    )

    precisou_augmentation = False
    X_aug_blocos = []
    y_aug_blocos = []

    for cls in range(len(CLASSES)):
        if cls >= len(class_counts): continue
        count = class_counts[cls]

        if count == 0 or cls == majority_class:
            continue

        ratio = max_count / count
        if ratio >= 1.5:
            precisou_augmentation = True
            print(f"🔁 Augmentation na classe {CLASSES[cls]}...")

            X_cls = X_train[y_train == cls]
            y_cls = y_train[y_train == cls]
            n_to_generate = max_count - count

            # O SEGREDO ESTÁ AQUI: Pré-aloca uma matriz 4D exata na memória!
            # Shape garantido: (Quantidade_Gerada, 224, 224, 3)
            X_temp = np.zeros((n_to_generate, X_train.shape[1], X_train.shape[2], X_train.shape[3]),
                              dtype=X_train.dtype)
            y_temp = np.zeros((n_to_generate,), dtype=y_train.dtype)

            aug_gen = datagen.flow(X_cls, y_cls, batch_size=32, shuffle=True)

            # Preenche os zeros com as imagens geradas
            for i in range(n_to_generate):
                x_batch, y_batch = next(aug_gen)
                X_temp[i] = x_batch[0]
                y_temp[i] = y_batch[0]

            X_aug_blocos.append(X_temp)
            y_aug_blocos.append(y_temp)

    if precisou_augmentation:
        # Junta o X_train original com a lista de blocos usando concatenação segura
        X_train_balanced = np.concatenate([X_train] + X_aug_blocos, axis=0)
        y_train_balanced = np.concatenate([y_train] + y_aug_blocos, axis=0)

        # Embaralhar
        indices = np.arange(len(X_train_balanced))
        np.random.shuffle(indices)
        X_train_balanced = X_train_balanced[indices]
        y_train_balanced = y_train_balanced[indices]

        unique, counts = np.unique(y_train_balanced, return_counts=True)
        print("✅ Amostras pós-augmentation:")
        for label, count in zip(unique, counts):
            print(f"Classe {CLASSES[label]}: {count} imagens")
    else:
        print("✅ Distribuição de classes aceitável, nenhum augmentation extra necessário.")
        X_train_balanced = X_train
        y_train_balanced = y_train

    # 5. Geradores e Treinamento
    train_datagen = ImageDataGenerator()
    val_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow(X_train_balanced, y_train_balanced, batch_size=32, shuffle=True)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=32, shuffle=False)

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[checkpoint],
        class_weight=class_weights,
        verbose=1
    )

    # 6. Salvamento de Probabilidades para Ensemble
    model.load_weights(checkpoint_path)

    y_pred_probs = model.predict(X_val, batch_size=32)
    y_test_probs = model.predict(X_test, batch_size=32)

    os.makedirs("probs", exist_ok=True)
    np.save(f"probs/{nome}_multiclass_test_probs.npy", y_test_probs)

    # 7. Decisão Multiclasse
    y_pred_labels = np.argmax(y_pred_probs, axis=1)

    # 8. Métricas Multiclasse
    acc = accuracy_score(y_val, y_pred_labels)
    recall = recall_score(y_val, y_pred_labels, average='macro', zero_division=0)
    precision = precision_score(y_val, y_pred_labels, average='macro', zero_division=0)
    f1 = f1_score(y_val, y_pred_labels, average='macro', zero_division=0)

    # Especificidade
    cm = confusion_matrix(y_val, y_pred_labels)
    especificidades = []
    for i in range(len(np.unique(y_val))):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        especificidades.append(spec)
    specificity = np.mean(especificidades) if especificidades else 0.0

    # Antes do return, após calcular o confusion_matrix:
    y_val_bin = label_binarize(y_val, classes=list(range(len(CLASSES))))
    auc_roc = roc_auc_score(y_val_bin, y_pred_probs, multi_class='ovr', average='macro')
    auc_pr = average_precision_score(y_val_bin, y_pred_probs, average='macro')



    # Cleanup final
    del y_pred_probs, y_pred_labels, X_train_balanced, y_train_balanced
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


# Lista de modelos a testar
modelos = {
    'InceptionV3': InceptionV3,
    #'DenseNet121': DenseNet121,
    #'ResNet50': ResNet50,
    #'ResNet101': ResNet101,
    #'MobileNetV2': MobileNetV2,
    #'EfficientNetB0': EfficientNetB0,
    #'EfficientNetB1': EfficientNetB1,
    #'EfficientNetB2': EfficientNetB2,
    #'EfficientNetB3': EfficientNetB3,
    #'EfficientNetB4': EfficientNetB4,
    #'VGG19': VGG19
}

# 1. Define o nome de um ÚNICO arquivo para salvar tudo
# 1. Define o nome de um ÚNICO arquivo para salvar tudo
arquivo_resultados = 'Resultados_Gerais_Endoscopia_Multiclasse.xlsx'

resultados = []

for nome, modelo in modelos.items():
    print(f"\n{'=' * 50}")
    print(f"🚀 INICIANDO TREINAMENTO: {nome}")
    print(f"{'=' * 50}")

    # Trava de segurança: Try/Except para evitar que o loop morra
    try:
        # A CORREÇÃO ESTÁ AQUI: Passando o parâmetro 'nome=nome'
        resultado = evaluate_model(
            model_class=modelo,
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
            nome=nome,  # <--- O Python precisa disso para salvar os arquivos!
            epochs=10  # Você pode mudar para 30 ou o número que preferir
        )

        # Coloca o nome do modelo como a PRIMEIRA coluna
        resultado_formatado = {'modelo': nome, **resultado}

        # Adiciona à lista
        resultados.append(resultado_formatado)

        # Converte para DataFrame
        df_resultados = pd.DataFrame(resultados)

        print(f"\n📊 --- Resultados Consolidados Até Agora ---")
        # Mostra as métricas principais
        print(df_resultados[['modelo', 'accuracy', 'f1-score', 'auc_pr']])

        # Salva a planilha unificada
        df_resultados.to_excel(arquivo_resultados, index=False)
        print(f"💾 Progresso salvo com sucesso em '{arquivo_resultados}'!")

    except Exception as e:
        print(f"\n❌ ERRO CRÍTICO ao processar o modelo {nome}: {e}")
        print("⏭️ Pulando para o próximo modelo da lista...")
        continue

print("\n🎉 TODOS OS TESTES FORAM CONCLUÍDOS!")
print(f"Acesse o arquivo '{arquivo_resultados}' para ver a tabela final comparativa.")