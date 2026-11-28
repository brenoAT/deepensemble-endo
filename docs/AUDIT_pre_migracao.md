# Auditoria Pré-Migração

**Data:** 2026-11-28  
**Escopo:** inventário somente leitura da pasta `C:\Users\timea\Downloads\Projeto2ºano`  
**Observação:** nenhum arquivo foi movido, renomeado ou apagado.

## 1. Scripts Python (`.py`)

Total: **23 scripts** em `Projeto2ºAno/` (excluindo `.venv`).

| Script | Descrição (1 linha) | Etapa provável do artigo |
|---|---|---|
| `Projeto2ºAno/Codigo_Inicial.py` | Pipeline inicial binário com transferência de aprendizado, focal loss, augmentation, avaliação e exportação de métricas em hold-out train/val/test. | Hold-out 60/20/20 / baseline inicial (11 CNNs / experimentação inicial) |
| `Projeto2ºAno/Código_inicial-MOdificado.py` | Variante modificada do código inicial (caminhos Google Drive/Colab), treina modelos selecionados e exporta resultados. | Hold-out 60/20/20 / baseline inicial |
| `Projeto2ºAno/Código_inicial-modificado(explicação).py` | Versão comentada/explicativa do pipeline inicial binário com carregamento, augmentation, treino e avaliação em hold-out. | Hold-out 60/20/20 / baseline inicial |
| `Projeto2ºAno/Código-modificado_Ensemble.py` | Variante do pipeline hold-out que também gera probabilidades de validação e executa ensemble (hard/soft/weighted) ao final. | Hold-out + ensembles (experimentação) |
| `Projeto2ºAno/Treinar-modelos.py` | Treina modelos (VGG19, ResNet50, EfficientNetB3) em `Dataset_Split/train-val`, salva melhores pesos. | Hold-out 60/20/20 / treino para seleção/comparação de modelos |
| `Projeto2ºAno/Predição de probabilidades.py` | Carrega pesos treinados e gera `probs/*_val_probs.npy` e `y_val.npy` para ensemble. | Suporte a ensembles |
| `Projeto2ºAno/Ensemble.py` | Calcula hard/soft/weighted soft voting a partir de probabilidades salvas (`y_val.npy` e probs por modelo). | Ensembles |
| `Projeto2ºAno/Ensemble_montagem.py` | Treina modelo(s) no split hold-out e salva pesos/probabilidades de validação para montagem de ensemble. | Hold-out + geração de probabilidades para ensembles |
| `Projeto2ºAno/Ensemble-Soft voting.py` | Avalia ensemble por soft voting (média de probabilidades), incluindo versões comentadas e versão final k-fold/test. | Ensembles (soft voting) |
| `Projeto2ºAno/Ensemble-Hard voting.py` | Avalia ensemble por hard voting (maioria), incluindo versões comentadas e versão final k-fold/test. | Ensembles (hard voting) |
| `Projeto2ºAno/Ensemble-Weighted soft voting.py` | Avalia ensemble por weighted soft voting, com pesos definidos e consolidação por k-fold/test. | Ensembles (weighted soft voting) |
| `Projeto2ºAno/Grid - Mlehores pesos.py` | Busca em grade (grid search) dos melhores pesos para ensemble, maximizando F1. | Grid search de pesos de ensemble |
| `Projeto2ºAno/Código-k-fold.py` | Treino/avaliação com StratifiedKFold (5 folds, execução manual por fold), salva pesos por fold e probabilidades de teste. | K-fold / avaliação robusta |
| `Projeto2ºAno/k-fold-ScrpitFinal.py` | Agrega arquivos Excel de resultados por fold e calcula médias por modelo. | K-fold (consolidação de resultados) |
| `Projeto2ºAno/Código-Preprocess.py` | Pipeline k-fold com função de pré-processamento/espaços de cor, análise qualitativa e avaliação; usa resize 299x299. | Color spaces / preprocessamento + k-fold |
| `Projeto2ºAno/Demosntração-imagens.py` | Gera visualização comparativa de filtros/espaços de cor (RGB, CLAHE, grayscale, HSV, YCrCb, YUV, XYZ). | Color spaces / demonstração |
| `Projeto2ºAno/Multiclass-código inicial.py` | Pipeline multiclasse (5 classes gastro) com focal loss esparsa, augmentation por classe, métricas e exportação. | Multiclasse |
| `Projeto2ºAno/progressive_finetuning.py` | Implementa/guia fine-tuning progressivo em duas fases (backbone congelado, depois descongelamento parcial) para multiclasse. | Progressive finetuning (multiclasse) |
| `Projeto2ºAno/Separar_Dataset.py` | Separa dataset binário em `train/val/test` por pastas de classe com proporções 80/10/10. | Preparação de dados (hold-out 60/20/20? script usa 80/10/10) |
| `Projeto2ºAno/Separa-dataset(multiclass).py` | Separa dataset Kvasir em `meu_dataset_gastro` com split 70/15/15 para 5 classes. | Preparação de dados (multiclasse) |
| `Projeto2ºAno/Contagem-dataset.py` | Conta imagens por pasta/classe em um diretório de dataset e imprime resumo. | Utilitário / outros |
| `Projeto2ºAno/FuncoesProjeto.py` | Função utilitária `PercorreArquivos` para listar arquivos de uma pasta via glob. | Utilitário / outros |
| `Projeto2ºAno/testes_Tensorflow.py` | Teste simples de ambiente TensorFlow/GPU (`tf.config.list_physical_devices`). | Utilitário / outros |

## 2. Pastas de dados, pesos e probabilidades

### 2.1 Pastas de dados

| Pasta | Tipo | Arquivos | Tamanho total (MB) | Observações |
|---|---:|---:|---:|---|
| `Projeto2ºAno/kvasir-dataset` | Dados (imagens) | 5.500 | 1.800,26 | Dataset fonte (referenciado por split multiclasse). |
| `Projeto2ºAno/Dataset` | Dados (imagens) | 4.000 | 1.194,18 | Dataset base binário. |
| `Projeto2ºAno/Dataset_Split` | Dados (imagens) | 4.000 | 1.194,18 | Split por pastas (script `Separar_Dataset.py` gera 80/10/10). |
| `Projeto2ºAno/meu_dataset_gastro` | Dados (imagens) | 2.500 | 588,11 | Dataset multiclasse (5 classes, split 70/15/15). |
| `Projeto2ºAno/Dataset_Split-T-T` | Dados (referenciado) | - | - | **Referenciado em scripts k-fold/preprocess**, mas **não encontrado** na pasta atual. |

### 2.2 Pesos (`.h5`)

| Pasta | Tipo | Arquivos | Tamanho total (MB) | `.h5` | `.npy` |
|---|---:|---:|---:|---:|---:|
| `Projeto2ºAno/weights` | Pesos de modelo | 31 | 4.707,02 | 31 | 0 |

### 2.3 Probabilidades (`.npy`)

| Pasta | Tipo | Arquivos | Tamanho total (MB) | `.h5` | `.npy` |
|---|---:|---:|---:|---:|---:|
| `Projeto2ºAno/probs` | Probabilidades/labels salvos | 34 | 0,11 | 0 | 34 |

### 2.4 Outras pastas relevantes (resultados, folds, ambiente, IDE)

| Pasta | Arquivos | Tamanho total (MB) | Conteúdo observado |
|---|---:|---:|---|
| `Projeto2ºAno/resultados-CNN_60-20-20` | 16 | 0,10 | Resultados/planilhas (inclui locks temporários do LibreOffice). |
| `Projeto2ºAno/resultados-CNN_inicial` | 13 | 0,11 | Resultados iniciais. |
| `Projeto2ºAno/Ensemble-30Epochs-5MOdels` | 3 | 0,01 | Artefatos/resultados de ensemble. |
| `Projeto2ºAno/Folds-DenseNet121` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-DenseNet121(299, val_acuracy)` | 6 | 0,03 | Resultados por fold (299, val_accuracy). |
| `Projeto2ºAno/Folds-EfficientNetB2` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-EfficientNetB2(299, val_accuracy)` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-InceptionV3` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-Inception(299, val_acuracy)` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-Inception50Epochs` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-Inception(HSV)` | 6 | 0,03 | Resultados por fold (HSV). |
| `Projeto2ºAno/Folds-Inception(YcrCb)` | 6 | 0,03 | Resultados por fold (YCrCb). |
| `Projeto2ºAno/Folds-Inception(YUV)` | 6 | 0,03 | Resultados por fold (YUV). |
| `Projeto2ºAno/Folds-Inception(XYZ)` | 6 | 0,03 | Resultados por fold (XYZ). |
| `Projeto2ºAno/Folds-MobileNetV2` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-MobileNetV2(299, val_accuracy)` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-ResNet50` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds-ResNet50(299, val_accuracy)` | 6 | 0,03 | Resultados por fold. |
| `Projeto2ºAno/Folds2-Inception(Clahe)` | 6 | 0,03 | Resultados por fold (CLAHE). |
| `Projeto2ºAno/Folds2-inception(GrayScale)` | 6 | 0,03 | Resultados por fold (grayscale). |
| `Projeto2ºAno/.idea` | 6 | 0,01 | Configuração de IDE (JetBrains). |
| `Projeto2ºAno/.venv` | 33.895 | 2.077,54 | Ambiente virtual Python (inclui pacotes; contém 3 `.h5` e 31 `.npy` internos de bibliotecas). |

## 3. Resolução de entrada nos scripts (treino/k-fold/preprocessamento)

Padrões pesquisados em `Projeto2ºAno/*.py`: `target_size`, `img_size`, `image_size`, `IMG_SIZE`, `IMAGE_SIZE`, `input_shape`, `224`, `244`, `299`, `resize(`, `256`, `300`, `331`.

| Script | Uso detectado | Valor/resolução observada |
|---|---|---|
| `Codigo_Inicial.py` | `cv2.resize(img, (224, 224))`, `input_shape` | **224x224** |
| `Código-k-fold.py` | `cv2.resize(img, (224, 224))`, `input_shape` | **224x224** |
| `Código-modificado_Ensemble.py` | `cv2.resize(img, (224, 224))`, `input_shape` | **224x224** |
| `Código-Preprocess.py` | `cv2.resize(img, (299, 299))`, `input_shape` | **299x299** |
| `Código_inicial-modificado(explicação).py` | `cv2.resize(img, (224, 224))`, `input_shape` | **224x224** |
| `Código_inicial-MOdificado.py` | `cv2.resize(img, (224, 224))` (2x), `input_shape` | **224x224** |
| `Demosntração-imagens.py` | `cv2.resize(img, (224, 224))`, `dpi=300` em savefig | **224x224** (display) |
| `Ensemble_montagem.py` | `cv2.resize(img, (224, 224))`, `input_shape` | **224x224** |
| `Multiclass-código inicial.py` | `cv2.resize(img, (224, 224))`, `input_shape`, comentário shape `(Q,224,224,3)` | **224x224** |
| `Predição de probabilidades.py` | `IMG_SIZE = (224, 224)`, `cv2.resize(img, IMG_SIZE)`, `input_shape` | **224x224** |
| `progressive_finetuning.py` | `input_shape=X_train.shape[1:]`, sem hardcode de resize detectado no arquivo | **Derivado dos dados de entrada** (não explícito no script) |
| `Treinar-modelos.py` | `IMG_SIZE = (224, 224)`, `cv2.resize(img, IMG_SIZE)`, `input_shape` | **224x224** |
| `Contagem-dataset.py` | Nenhum padrão de resolução/resize detectado | N/A |
| `Ensemble.py` | Nenhum padrão detectado | N/A |
| `Ensemble-Hard voting.py` | Nenhum padrão detectado | N/A |
| `Ensemble-Soft voting.py` | Nenhum padrão detectado | N/A |
| `Ensemble-Weighted soft voting.py` | Nenhum padrão detectado | N/A |
| `FuncoesProjeto.py` | Nenhum padrão detectado | N/A |
| `Grid - Mlehores pesos.py` | Nenhum padrão detectado | N/A |
| `k-fold-ScrpitFinal.py` | Nenhum padrão detectado | N/A |
| `Separar_Dataset.py` | Nenhum padrão detectado | N/A |
| `Separa-dataset(multiclass).py` | Nenhum padrão detectado | N/A |
| `testes_Tensorflow.py` | Nenhum padrão detectado | N/A |

**Mais frequente entre scripts com resolução explícita:** **224x224** (11 scripts). Exceção explícita: `Código-Preprocess.py` usa **299x299**. `progressive_finetuning.py` usa `input_shape` dinâmico.

## 4. Arquivos temporários, IDE e ambiente

### 4.1 Arquivos temporários encontrados

| Caminho | Tamanho (bytes) | Tipo |
|---|---:|---|
| `Projeto2ºAno/resultados-CNN_60-20-20/.~lock.Dataset-endoscopy-DenseNet121.xlsx#` | 85 | Lock LibreOffice |
| `Projeto2ºAno/resultados-CNN_60-20-20/.~lock.Dataset-endoscopy-EfficientNetB2.xlsx#` | 85 | Lock LibreOffice |
| `Projeto2ºAno/resultados-CNN_60-20-20/.~lock.Dataset-endoscopy-ResNet101.xlsx#` | 85 | Lock LibreOffice |
| `Projeto2ºAno/resultados-CNN_60-20-20/.~lock.Dataset-endoscopy-ResNet50.xlsx#` | 85 | Lock LibreOffice |

Busca por padrões `.~lock*`, `.DS_Store`, `*.tmp`, `Thumbs.db`: **apenas os 4 locks acima** encontrados no projeto.

### 4.2 Pastas de IDE/ambiente no nível do projeto

| Pasta | Observação |
|---|---|
| `Projeto2ºAno/.idea` | Pasta de configuração JetBrains/IDE. |
| `Projeto2ºAno/.venv` | Ambiente virtual Python. |
| `.vscode` | **Não encontrado** no nível `Projeto2ºAno`. |
| `venv` | **Não encontrado** (existe `.venv`). |
| `__pycache__` (projeto) | **Não encontrado** fora de `.venv` na busca recursiva por nome de diretório; caches encontrados estão dentro de `.venv`. |

## 5. Observações rápidas para decisão

- Existem **múltiplas variantes** do pipeline inicial/k-fold/ensemble com grande sobreposição de código.
- `Dataset_Split-T-T` é referenciado por scripts de k-fold/preprocess, mas **não está presente** no diretório auditado.
- Resolução predominante é **224x224**; `Código-Preprocess.py` é exceção com **299x299**.
- O `.venv` está dentro do projeto e representa ~2,08 GB do total.
- Há 4 arquivos de lock do LibreOffice em `resultados-CNN_60-20-20`.

---
*Relatório gerado automaticamente por auditoria somente leitura; aguardando confirmação antes de qualquer ação de migração/limpeza.*
