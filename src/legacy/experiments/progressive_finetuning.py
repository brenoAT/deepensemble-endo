# =============================================================================
# FINE-TUNING PROGRESSIVO — GUIA DE APLICAÇÃO COMPLETO
# =============================================================================
# ONDE APLICAR NO SEU CÓDIGO:
#   1. Substitua a função `build_model` pela `build_model_fase1` abaixo.
#   2. Substitua a função `evaluate_model` pela `evaluate_model_progressivo`.
#   3. Mantenha tudo o mais (CLASSES, load_dataset, augmentation, etc.) igual.
#   4. No loop de modelos (for nome, modelo in modelos.items():), apenas
#      troque a chamada de evaluate_model por evaluate_model_progressivo.
# =============================================================================

import numpy as np
import os
import gc
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Input, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
)
from tensorflow.keras import backend as K
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, roc_auc_score, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import label_binarize
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# =============================================================================
# BLOCO 1 — CONSTRUÇÃO DO MODELO (substitui seu build_model original)
# =============================================================================
# ONDE COLOCAR: logo abaixo da sua classe SparseMulticlassFocalLoss,
#               no lugar da função build_model que você já tem.
# =============================================================================
def build_model_fase1(model_class, input_shape, num_classes):
    """
    Constrói o modelo para a FASE 1 do fine-tuning progressivo.

    Diferenças em relação ao seu build_model original:
    - Usa API funcional (Model) em vez de Sequential, expondo o base_model
      como objeto separado — isso é obrigatório para descongelar camadas depois.
    - O backbone começa 100% congelado (base_model.trainable = False).
    - O classificador tem BatchNormalization entre as Dense, o que estabiliza
      o treino quando os pesos iniciais são aleatórios (fase 1).
    - Retorna (model, base_model) — o base_model é necessário na fase 2
      para saber quais camadas descongelar.

    NÃO compile o modelo aqui — a compilação é feita em evaluate_model_progressivo
    porque as fases usam learning rates diferentes.
    """
    # ── Backbone pré-treinado no ImageNet, sem o topo classificador ──────────
    base_model = model_class(
        weights='imagenet',
        include_top=False,
        input_tensor=Input(shape=input_shape)
    )

    # Congela TODO o backbone na fase 1.
    # O gradiente vai fluir só pelo classificador novo (pesos aleatórios).
    # Isso protege os pesos ImageNet de serem destruídos logo de cara.
    base_model.trainable = False

    # ── Novo classificador construído sobre a saída do backbone ───────────────
    # GlobalAveragePooling2D é preferível a Flatten para transfer learning:
    # produz um vetor compacto e é mais resistente a overfitting.
    x = base_model.output
    x = GlobalAveragePooling2D()(x)

    # Primeira camada densa com BN: estabiliza a distribuição das ativações
    # durante a fase 1, quando os gradientes do classificador são grandes.
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    # Segunda camada densa
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Camada de saída: um neurônio por classe, ativação softmax para multiclasse
    output = Dense(num_classes, activation='softmax')(x)

    # Une backbone + classificador num único grafo computacional
    model = Model(inputs=base_model.input, outputs=output)

    # Retorna os dois separados: model para treinar, base_model para descongelar
    return model, base_model


# =============================================================================
# BLOCO 2 — DESCONGELAMENTO SELETIVO (exclusivo da fase 2)
# =============================================================================
# ONDE COLOCAR: logo abaixo de build_model_fase1.
# Esta função é chamada INTERNAMENTE por evaluate_model_progressivo.
# Você não precisa chamá-la diretamente no seu código principal.
# =============================================================================
def _descongelar_backbone_para_fase2(base_model, n_camadas_fine=40):
    """
    Prepara o backbone para a Fase 2: descongela as últimas N camadas,
    mas mantém todas as BatchNormalization do backbone em modo de inferência.

    Por que descongelar só as últimas N camadas?
    - As primeiras camadas aprenderam detectores universais (bordas, texturas)
      que funcionam para qualquer domínio — não precisam mudar.
    - As últimas camadas aprenderam features de alto nível do ImageNet
      (partes de animais, objetos cotidianos) que precisam ser readaptadas
      para mucosa, pólipos e esofagite.

    Por que manter as BatchNorm do backbone congeladas?
    - As BN do backbone armazenam média e variância calculadas sobre milhões
      de imagens ImageNet. Seu dataset médico é muito menor — se você
      permitir que essas estatísticas sejam recalculadas com seu batch pequeno,
      o treino desestabiliza e a acurácia despenca nas primeiras épocas da fase 2.
    - Mantê-las congeladas (modo inferência) preserva as estatísticas do ImageNet
      como um âncora estável durante o fine-tuning.

    Parâmetros:
    -----------
    base_model      : O objeto base_model retornado por build_model_fase1.
    n_camadas_fine  : Número de camadas do FINAL do backbone a descongelar.
                      Referência por modelo:
                        InceptionV3     (311 camadas) → recomendado: 30–50
                        EfficientNetB0  (237 camadas) → recomendado: 20–40
                        EfficientNetB3  (385 camadas) → recomendado: 40–60
                        DenseNet121     (427 camadas) → recomendado: 40–60
                        ResNet50        (175 camadas) → recomendado: 20–30
                        MobileNetV2     (155 camadas) → recomendado: 15–25
                      Regra geral: comece com ~10–15% do total de camadas.
                      Aumente se val_accuracy da fase 2 não superar a fase 1.
    """
    # Passo 1: Habilita trainable em todo o backbone (ponto de partida)
    base_model.trainable = True

    # Passo 2: Recongela tudo EXCETO as últimas n_camadas_fine
    total = len(base_model.layers)
    for layer in base_model.layers[:total - n_camadas_fine]:
        layer.trainable = False

    # Passo 3: Independente do passo 2, garante que TODAS as BatchNorm
    # do backbone (descongeladas ou não) fiquem em modo de inferência.
    # Isso preserva as estatísticas ImageNet e evita instabilidade.
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    # Log para debug — útil para confirmar a configuração antes de treinar
    treinaveis = sum(1 for l in base_model.layers if l.trainable)
    congeladas = total - treinaveis
    print(f"\n📊 Configuração do backbone para Fase 2:")
    print(f"   Total de camadas no backbone : {total}")
    print(f"   Camadas descongeladas        : {treinaveis}")
    print(f"   Camadas congeladas (+ BN)    : {congeladas}")

    return base_model


# =============================================================================
# BLOCO 3 — CALLBACKS REUTILIZÁVEIS
# =============================================================================
# ONDE COLOCAR: logo abaixo de _descongelar_backbone_para_fase2.
# Centraliza a criação de callbacks para não duplicar código entre fases.
# =============================================================================
def _criar_callbacks(checkpoint_path, fase):
    """
    Cria e retorna a lista de callbacks para uma fase de treino.

    Por que callbacks diferentes por fase?

    Fase 1 (classificador novo):
    - EarlyStopping com patience=8: o classificador pode demorar mais para
      convergir pois começa do zero — patience generoso evita parada prematura.
    - ReduceLROnPlateau com patience=4: começa a reduzir antes do early stopping.

    Fase 2 (fine-tuning do backbone):
    - EarlyStopping com patience=5: o backbone já estava pré-treinado, então
      a adaptação é mais rápida — patience menor evita overfitting tardio.
    - ReduceLROnPlateau com patience=3: reage mais rápido a platôs porque
      a janela de melhoria é menor na fase 2.

    Em ambas as fases, o ModelCheckpoint monitora val_accuracy e salva
    APENAS o melhor estado — isso é o checkpoint que será carregado no
    início da fase seguinte e na avaliação final.
    """
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        save_weights_only=True,   # salva só pesos, não a arquitetura inteira
        verbose=1
    )

    if fase == 1:
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,       # divide LR por 2 quando estagna
            patience=4,       # espera 4 épocas sem melhora antes de reduzir
            min_lr=1e-7,      # limite inferior — nunca abaixo disso
            verbose=1
        )
        early_stop = EarlyStopping(
            monitor='val_accuracy',
            patience=8,                  # para se não melhorar em 8 épocas
            restore_best_weights=False,  # NÃO restaura — confiamos no checkpoint
            verbose=1
        )
    else:  # fase == 2
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,       # mais reativo na fase 2
            min_lr=1e-8,      # limite ainda menor — LR de fine-tuning é pequena
            verbose=1
        )
        early_stop = EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=False,
            verbose=1
        )

    return [checkpoint, reduce_lr, early_stop]


# =============================================================================
# BLOCO 4 — EVALUATE_MODEL_PROGRESSIVO
# =============================================================================
# ONDE COLOCAR: substitui EXATAMENTE sua função evaluate_model original.
# No loop principal (for nome, modelo in modelos.items():), troque:
#
#   resultado = evaluate_model(model_class=modelo, ...)
#
# por:
#
#   resultado = evaluate_model_progressivo(model_class=modelo, ...)
#
# Os parâmetros de entrada e o dicionário de retorno são idênticos
# ao seu evaluate_model original — sem quebrar o resto do código.
# =============================================================================
def evaluate_model_progressivo(
    model_class,
    X_train, y_train,
    X_val,   y_val,
    X_test,  y_test,
    nome,
    CLASSES,
    epochs_fase1=20,   # épocas máximas para a fase 1 (EarlyStopping vai parar antes)
    epochs_fase2=20,   # épocas máximas para a fase 2
    n_camadas_fine=40, # quantas camadas do backbone descongelar na fase 2
    batch_size=16,     # aumentado de 8 para 16: BN precisa de batches maiores
):
    """
    Pipeline completo de fine-tuning progressivo em 2 fases.

    FASE 1 — Aquece o classificador (backbone 100% congelado):
      - LR inicial: 1e-4 (padrão Adam)
      - O classificador aprende a "ler" as features do backbone sem perturbá-lo
      - Dura até EarlyStopping ou epochs_fase1, o que vier primeiro

    FASE 2 — Fine-tunes o backbone (últimas N camadas descongeladas):
      - LR inicial: 1e-5 (10x menor que fase 1)
      - Parte do MELHOR checkpoint da fase 1 (não do último estado)
      - As últimas N camadas do backbone se adaptam ao domínio médico
      - BatchNorm do backbone permanece congelada (estatísticas ImageNet)

    Avaliação final usa o MELHOR checkpoint da fase 2.
    Salva probabilidades em .npy para ensemble posterior (igual ao original).
    """
    # ── Limpeza de memória (igual ao seu original) ────────────────────────────
    K.clear_session()
    gc.collect()

    # ── Cálculo de pesos de classe (igual ao seu original) ───────────────────
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = dict(zip(np.unique(y_train), class_weights_array))

    print("\n⚖️  Pesos balanceados calculados:")
    for c, w in class_weights.items():
        print(f"   Classe {CLASSES[c]}: {w:.4f}")

    # ── Caminhos de checkpoint separados por fase ─────────────────────────────
    # É fundamental ter checkpoints distintos: a fase 2 parte do melhor
    # estado da fase 1, não do estado final (que pode ter regredido).
    os.makedirs("weights", exist_ok=True)
    ckpt_fase1 = f"weights/{nome}_fase1_best.weights.h5"
    ckpt_fase2 = f"weights/{nome}_fase2_best.weights.h5"

    # ── Geradores de dados (igual ao seu original, batch_size ajustado) ───────
    # O augmentation pesado já foi feito antes (seu código de balanceamento)
    # Aqui só usamos augmentation leve nos geradores em tempo real
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    val_datagen = ImageDataGenerator()  # sem augmentation na validação

    train_generator = train_datagen.flow(
        X_train, y_train, batch_size=batch_size, shuffle=True
    )
    val_generator = val_datagen.flow(
        X_val, y_val, batch_size=batch_size, shuffle=False
    )

    # =========================================================================
    # FASE 1: Treina SÓ o classificador, backbone 100% congelado
    # =========================================================================
    print(f"\n{'='*55}")
    print(f"  [{nome}] FASE 1 — Aquecendo o classificador")
    print(f"  Backbone: congelado | LR: 1e-4 | Épocas máx: {epochs_fase1}")
    print(f"{'='*55}")

    # Constrói o modelo com backbone congelado
    model, base_model = build_model_fase1(
        model_class=model_class,
        input_shape=X_train.shape[1:],
        num_classes=len(CLASSES)
    )

    # Compila com LR padrão — só o classificador vai aprender
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=SparseMulticlassFocalLoss(          # sua loss customizada, sem alteração
            gamma=2.0,
            class_weight=class_weights,
            num_classes=len(CLASSES)
        ),
        metrics=['accuracy']
    )

    # Treina a fase 1
    history_fase1 = model.fit(
        train_generator,
        epochs=epochs_fase1,
        validation_data=val_generator,
        callbacks=_criar_callbacks(ckpt_fase1, fase=1),
        class_weight=class_weights,
        verbose=1
    )

    melhor_val_acc_fase1 = max(history_fase1.history['val_accuracy'])
    print(f"\n✅ Fase 1 concluída. Melhor val_accuracy: {melhor_val_acc_fase1:.4f}")

    # =========================================================================
    # FASE 2: Fine-tunes as últimas N camadas do backbone
    # =========================================================================
    print(f"\n{'='*55}")
    print(f"  [{nome}] FASE 2 — Fine-tuning do backbone")
    print(f"  Backbone: parcialmente descongelado ({n_camadas_fine} camadas)")
    print(f"  LR: 1e-5 | Épocas máx: {epochs_fase2}")
    print(f"{'='*55}")

    # PASSO CRÍTICO: carrega o MELHOR estado da fase 1 (não o último)
    # Sem isso, você parte de um estado que pode ter regredido nas últimas épocas
    model.load_weights(ckpt_fase1)
    print(f"✅ Pesos da Fase 1 carregados de: {ckpt_fase1}")

    # Descongela as últimas N camadas do backbone (BatchNorm permanece congelada)
    base_model = _descongelar_backbone_para_fase2(base_model, n_camadas_fine)

    # OBRIGATÓRIO recompilar após mudar trainable:
    # O Keras consolida quais parâmetros são treináveis no momento do compile.
    # Se não recompilar, o backbone continua congelado mesmo após trainable=True.
    # LR 10x menor que fase 1: o backbone já tem bons pesos, queremos ajustar,
    # não reescrever. Um LR alto aqui causaria catastrophic forgetting.
    model.compile(
        optimizer=Adam(learning_rate=1e-5),   # <── 10x menor que fase 1
        loss=SparseMulticlassFocalLoss(
            gamma=2.0,
            class_weight=class_weights,
            num_classes=len(CLASSES)
        ),
        metrics=['accuracy']
    )

    # Treina a fase 2
    history_fase2 = model.fit(
        train_generator,
        epochs=epochs_fase2,
        validation_data=val_generator,
        callbacks=_criar_callbacks(ckpt_fase2, fase=2),
        class_weight=class_weights,
        verbose=1
    )

    melhor_val_acc_fase2 = max(history_fase2.history['val_accuracy'])
    print(f"\n✅ Fase 2 concluída. Melhor val_accuracy: {melhor_val_acc_fase2:.4f}")
    print(f"   Ganho fase 1 → fase 2: "
          f"{(melhor_val_acc_fase2 - melhor_val_acc_fase1)*100:+.2f}%")

    # =========================================================================
    # AVALIAÇÃO FINAL — usa o melhor checkpoint da fase 2
    # =========================================================================
    # Carrega o melhor estado da fase 2 para avaliação
    model.load_weights(ckpt_fase2)
    print(f"\n🔍 Avaliando com o melhor modelo da Fase 2...")

    # Predições na validação e no teste
    y_val_probs  = model.predict(X_val,  batch_size=batch_size)
    y_test_probs = model.predict(X_test, batch_size=batch_size)

    # Salva probabilidades para ensemble (igual ao seu original)
    os.makedirs("probs", exist_ok=True)
    np.save(f"probs/{nome}_multiclass_val_probs.npy",  y_val_probs)
    np.save(f"probs/{nome}_multiclass_test_probs.npy", y_test_probs)

    # Decisão multiclasse: argmax sobre as probabilidades
    y_pred_labels = np.argmax(y_val_probs, axis=1)

    # ── Métricas (igual ao seu original) ─────────────────────────────────────
    acc       = accuracy_score(y_val, y_pred_labels)
    recall    = recall_score(y_val, y_pred_labels, average='macro', zero_division=0)
    precision = precision_score(y_val, y_pred_labels, average='macro', zero_division=0)
    f1        = f1_score(y_val, y_pred_labels, average='macro', zero_division=0)

    # Especificidade por classe (igual ao seu original)
    cm = confusion_matrix(y_val, y_pred_labels)
    especificidades = []
    for i in range(len(np.unique(y_val))):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        especificidades.append(spec)
    specificity = np.mean(especificidades)

    # AUC-ROC e AUC-PR (BUG CORRIGIDO: calculadas antes do return)
    # Usamos y_val_probs que ainda está em memória — sem precisar recarregar
    y_val_bin = label_binarize(y_val, classes=list(range(len(CLASSES))))
    auc_roc = roc_auc_score(
        y_val_bin, y_val_probs, multi_class='ovr', average='macro'
    )
    auc_pr = average_precision_score(
        y_val_bin, y_val_probs, average='macro'
    )

    print(f"\n📊 Métricas finais [{nome}]:")
    print(f"   Accuracy   : {acc:.4f}")
    print(f"   F1-score   : {f1:.4f}")
    print(f"   AUC-ROC    : {auc_roc:.4f}")
    print(f"   AUC-PR     : {auc_pr:.4f}")
    print(f"   Specificity: {specificity:.4f}")

    # ── Limpeza de memória (igual ao seu original) ────────────────────────────
    del y_val_probs, y_pred_labels
    K.clear_session()
    del model
    gc.collect()

    # Retorna o mesmo dicionário do seu evaluate_model original
    # O loop principal (for nome, modelo in modelos.items()) não precisa mudar
    return {
        'accuracy':    acc,
        'recall':      recall,
        'precision':   precision,
        'f1-score':    f1,
        'specificity': specificity,
        'auc_roc':     auc_roc,
        'auc_pr':      auc_pr
    }


# =============================================================================
# REFERÊNCIA: como fica o seu loop principal após a substituição
# =============================================================================
# O código abaixo é apenas referência visual — não execute este bloco isolado.
# Cole-o no lugar do seu loop atual no arquivo principal.
#
# for nome, modelo in modelos.items():
#     print(f"\n{'='*50}")
#     print(f"🚀 INICIANDO TREINAMENTO: {nome}")
#     print(f"{'='*50}")
#
#     try:
#         resultado = evaluate_model_progressivo(  # <── única mudança aqui
#             model_class=modelo,
#             X_train=X_train, y_train=y_train,
#             X_val=X_val,     y_val=y_val,
#             X_test=X_test,   y_test=y_test,
#             nome=nome,
#             CLASSES=CLASSES,         # <── passa CLASSES como argumento
#             epochs_fase1=20,
#             epochs_fase2=20,
#             n_camadas_fine=40,       # ajuste por modelo (ver tabela na docstring)
#             batch_size=16,
#         )
#
#         resultado_formatado = {'modelo': nome, **resultado}
#         resultados.append(resultado_formatado)
#         df_resultados = pd.DataFrame(resultados)
#         df_resultados.to_excel(arquivo_resultados, index=False)
#         print(f"💾 Progresso salvo em '{arquivo_resultados}'!")
#
#     except Exception as e:
#         print(f"\n❌ ERRO ao processar {nome}: {e}")
#         continue
