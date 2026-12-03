# DeepEnsemble-Endo — Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas

[![Artigo](https://img.shields.io/badge/Artigo-Artefactum%20v25i112.002-blue)](#-artigo-publicado)
[![DOI](https://img.shields.io/badge/DOI-a%20confirmar-lightgrey)](#-artigo-publicado)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📄 Artigo Publicado

- **Título:** Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas
- **Periódico:** Artefactum, v25i112.002
- **DOI:** *a confirmar / conforme artigo publicado*
- **Autores:** Breno Augusto Tamanini; Danilo Maia Oliveira; Marcos Raffael Almeida Amorim; Felipe da Costa Mota; José Leal Rodrigues; Genilson Vieira Martins; João Otávio Bandeira Diniz; Luiz Otávio de Oliveira Souza Júnior
- **Contato:** felipecosta3358@gmail.com

```bibtex
@article{deepensemble_endo_artefactum_v25i112002,
  title   = {Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas},
  author  = {Tamanini, Breno Augusto and Oliveira, Danilo Maia and Amorim, Marcos Raffael Almeida and Mota, Felipe da Costa and Rodrigues, José Leal and Martins, Genilson Vieira and Diniz, João Otávio Bandeira and Souza Júnior, Luiz Otávio de Oliveira},
  journal = {Artefactum},
  volume  = {v25i112.002},
  year    = {2026},
  doi     = {<a-confirmar>}
}
```

## Visão Geral

O projeto investiga o uso de **ensembles de Deep Learning** para diagnóstico binário de lesões endoscópicas a partir de imagens do Kvasir v1. A proposta **DeepEnsemble-Endo** combina CNNs pré-treinadas com **Weighted Soft Voting** e **grid search de pesos** (Eq. 4), maximizando F1.

Pipeline (visão geral, Figura 1 do artigo):

```text
Kvasir v1 -> Pré-processamento/Split -> 11 CNNs (hold-out 80/20, 224x224)
         -> Seleção Top-5 por F1 (Alg. 1) -> K-Fold estratificado (k=5)
         -> Probabilidades por fold/test -> Ensembles (Eqs. 1-3)
         -> Grid Search de pesos (Eq. 4, passo 0.05, Σw=1)
         -> Weighted Soft Voting otimizado (Tabela 3)
```

## Dataset

- **Kvasir v1** (Pogorelov et al., 2017): https://datasets.simula.no/kvasir/
- **Cenário binário do pipeline:** 4.000 imagens — `Normal` = 1.500 (classe 0) e `N_Normal` = 2.500 (classe 1).
- **Split 80/10/10 gerado por `src/01_split_dataset.py`:**

  | Split | Normal | N_Normal | Total |
  |---|---:|---:|---:|
  | `train` | 1.200 | 2.000 | 3.200 |
  | `val` | 150 | 250 | 400 |
  | `test` | 150 | 250 | 400 |
  | **Total** | **1.500** | **2.500** | **4.000** |

- **Resolução:** 224×224 em todo o pipeline (Seção 2.1).
- **Cenário multiclasse experimental:** 2.500 imagens (fora do escopo das Tabelas 1–3).
- Instruções de download/organização: [`data/README_data.md`](data/README_data.md).

```text
Dataset/            # dataset binário organizado por classe (não versionado)
Dataset_Split/      # split train/val/test gerado por script (não versionado)
kvasir-dataset/     # fonte original Kvasir (não versionado)
```

As três pastas acima estão listadas no `.gitignore`. `meu_dataset_gastro/` e `weights/` também **não são versionados**.

## Método

- **Seção 2.2 — 11 CNNs avaliadas (Tabela 1):** DenseNet121, ResNet50, ResNet101, InceptionV3, MobileNetV2, EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3, EfficientNetB4, VGG19.
- **Seção 2.3 — Algoritmo 1 / top-5:** DenseNet121, ResNet50, InceptionV3, MobileNetV2, EfficientNetB2.
- **Seção 2.4 — Ensembles:**
  - **Eq. 1:** Majority/Hard Voting
  - **Eq. 2:** Soft Voting
  - **Eq. 3:** Weighted Soft Voting
  - **Eq. 4:** Grid search de pesos (`step=0.05`, `Σw=1`, busca exaustiva em `[0,1]^4`, `w5 = 1 - soma`)
- **Seção 2.5 — Avaliação:** 7 métricas; k=5 estratificado no protocolo de avaliação robusta.

## Resultados Finais

### Tabela 1 — hold-out 80/20, 11 CNNs, 224×224

Fonte: [`results/tabela1_holdout_11cnns.xlsx`](results/tabela1_holdout_11cnns.xlsx).

| Rank | Modelo | Accuracy | Recall | Precision | F1 | Specificity | AUC-ROC | AUC-PR |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | DenseNet121 | 0.9650 | 0.9640 | 0.979675 | 0.971774 | 0.966667 | 0.990640 | 0.994878 |
| 2 | ResNet50 | 0.9600 | 0.9560 | 0.979508 | 0.967611 | 0.966667 | 0.988187 | 0.993728 |
| 3 | InceptionV3 | 0.9575 | 0.9680 | 0.964143 | 0.966068 | 0.940000 | 0.993520 | 0.996221 |
| 4 | MobileNetV2 | 0.9450 | 0.9640 | 0.948819 | 0.956349 | 0.913333 | 0.984373 | 0.991680 |
| 5 | EfficientNetB2 | 0.9425 | 0.9400 | 0.967078 | 0.953347 | 0.946667 | 0.981627 | 0.989467 |
| 6 | ResNet101 | 0.9375 | 0.9360 | 0.962963 | 0.949290 | 0.940000 | 0.985467 | 0.992015 |
| 7 | EfficientNetB4 | 0.9275 | 0.9120 | 0.970213 | 0.940206 | 0.953333 | 0.973760 | 0.985614 |
| 8 | EfficientNetB3 | 0.9100 | 0.9520 | 0.908397 | 0.929688 | 0.840000 | 0.973440 | 0.985310 |
| 9 | EfficientNetB1 | 0.9000 | 0.9480 | 0.897727 | 0.922179 | 0.820000 | 0.958453 | 0.975317 |
| 10 | EfficientNetB0 | 0.7100 | 0.9800 | 0.688202 | 0.808581 | 0.260000 | 0.797600 | 0.879462 |
| 11 | VGG19 | 0.6250 | 1.0000 | 0.625000 | 0.769231 | 0.000000 | 0.452773 | 0.675222 |

### Tabela 2 — k-fold estratificado (k=5), médias do top-5, 224×224

Fonte: [`results/tabela2_kfold_top5.xlsx`](results/tabela2_kfold_top5.xlsx) (25 folds + 5 médias).

| Modelo | Accuracy | Recall | Precision | F1 | Specificity | AUC-ROC | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseNet121 | 0.947188 | 0.9480 | 0.966949 | 0.957310 | 0.945833 | 0.987356 | 0.993094 |
| ResNet50 | 0.944063 | 0.9345 | 0.975250 | 0.954329 | 0.960000 | 0.984492 | 0.991599 |
| InceptionV3 | 0.955625 | 0.9530 | 0.975500 | 0.964085 | 0.960000 | 0.986954 | 0.993161 |
| MobileNetV2 | 0.942812 | 0.9555 | 0.953473 | 0.954313 | 0.921667 | 0.984129 | 0.991580 |
| EfficientNetB2 | 0.923438 | 0.9295 | 0.947646 | 0.938368 | 0.913333 | 0.974383 | 0.985678 |

### Tabela 3 — ensembles (Eqs. 1–3)

Fonte: [`results/tabela3_ensembles.xlsx`](results/tabela3_ensembles.xlsx). Threshold = 0.5.

| Ensemble | Accuracy | Precision | Recall | F1 | Specificity | TN | FP | FN | TP | AUC-ROC | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority Voting (Eq. 1) | 0.9575 | 0.989496 | 0.942 | 0.965164 | 0.983333 | 295 | 5 | 29 | 471 | 0.993640 | 0.996560 |
| Soft Voting (Eq. 2) | 0.9625 | 0.991632 | 0.948 | 0.969325 | 0.986667 | 296 | 4 | 26 | 474 | 0.993640 | 0.996560 |
| **Weighted Soft Voting (Eq. 3, otimizado)** | **0.9650** | **0.989627** | **0.954** | **0.971487** | **0.983333** | **295** | **5** | **23** | **477** | **0.993100** | **0.996358** |

### Otimização de pesos (Eq. 4)

- **Combinações avaliadas:** 10.626 (`step=0.05`, `threshold=0.5`, objetivo `max_f1`).
- **Pesos ótimos:**

  | Modelo | Peso |
  |---|---:|
  | DenseNet121 | 0.25 |
  | ResNet50 | 0.05 |
  | InceptionV3 | 0.05 |
  | MobileNetV2 | 0.55 |
  | EfficientNetB2 | 0.10 |
  | **Soma** | **1.00** |

- **Métricas do weighted soft voting otimizado:** `acc = 0.965000`, `F1 = 0.971487`.
- **Artefatos:** [`probs/weights_optimized.json`](probs/weights_optimized.json) e [`results/grid_search_weights.csv`](results/grid_search_weights.csv).

### Artigo vs. reprodução

| Métrica | Artigo | Reproduzido | Δ |
|---|---:|---:|---:|
| Accuracy | 0.9663 | **0.9650** | −0.0013 |
| F1 | 0.9725 | **0.971487** | −0.0010 |

A diferença está dentro de ±0.005 e é atribuída a arredondamento, empates no grid e versões de biblioteca — não a mudança de algoritmo.

> Tabelas 1–3 consolidadas também em [`results/tabelas_consolidadas.xlsx`](results/tabelas_consolidadas.xlsx) (abas `Tabela1_Holdout`, `Tabela2_KFold`, `Tabela3_Ensembles`).

## Reprodutibilidade em segundos ⚡

O diretório `probs/` versiona as 34 probabilidades `.npy` + `weights_optimized.json` (~110 KB) necessárias para reproduzir as Tabelas 2–3 **sem treinar modelos**:

```bash
python -m src.05_ensembles
python -m src.06_grid_search_weights
python -m src.05_ensembles   # relê com pesos otimizados
python -m src.07_evaluate
```

Isso recalcula os ensembles, otimiza pesos pela Eq. 4 e gera `results/tabela3_ensembles.xlsx`, `results/grid_search_weights.csv` e `results/tabelas_consolidadas.xlsx`.

## Estrutura do Projeto

```text
.
├── configs/
│   └── experiment_config.py
├── data/
│   └── README_data.md
├── docs/
│   └── Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas.pdf
├── notebooks/
│   └── Pipeline_Completo.ipynb
├── probs/                      # 34 .npy + weights_optimized.json
├── results/
│   ├── tabela1_holdout_11cnns.xlsx
│   ├── tabela2_kfold_top5.xlsx
│   ├── tabela3_ensembles.xlsx
│   ├── tabelas_consolidadas.xlsx
│   └── grid_search_weights.csv
├── src/
│   ├── 01_split_dataset.py
│   ├── 02_train_baseline.py
│   ├── 03_train_kfold.py
│   ├── 04_consolidate_kfold.py
│   ├── 05_ensembles.py
│   ├── 06_grid_search_weights.py
│   └── 07_evaluate.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Instalação

```bash
git clone <URL_DO_REPOSITORIO>
cd <PASTA_DO_REPOSITORIO>
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

- **Fluxo rápido (05–07):** apenas `numpy`, `pandas`, `scikit-learn` e `openpyxl`.
- **Pipeline completo (01–04):** adicionalmente `tensorflow>=2.13` e `opencv-python`; GPU recomendada.

## Como rodar

Ordem completa (reprodução do zero):

```bash
python -m src.01_split_dataset --source Dataset --dest Dataset_Split --seed 42
python -m src.02_train_baseline --dataset-dir Dataset_Split --epochs 10 --img-size 224
python -m src.03_train_kfold --dataset-dir Dataset_Split --k 5 --epochs 30 --img-size 224
python -m src.04_consolidate_kfold --folds-dir . --model DenseNet121 --output results/tabela2_kfold_top5.xlsx
# repita o 04_ para ResNet50, InceptionV3, MobileNetV2 e EfficientNetB2
python -m src.06_grid_search_weights
python -m src.05_ensembles
python -m src.07_evaluate
```

> `02_` treina as 11 CNNs da Tabela 1 e `03_` o top-5 da Tabela 2 por padrão (`--models` permite selecionar subconjuntos). O `04_` usa `--folds-dir` e `--model`; `--pattern` cobre os XLSX `Resultados_*_fold*.xlsx`.
>
> Observação: na segunda passada, `06` roda antes de `05` para que `05` leia `probs/weights_optimized.json`.

## Notas de reprodução

### Fluxo rápido (reprodução em segundos, sem GPU)

As Tabelas 2 e 3 do artigo podem ser reproduzidas **sem treinar**, usando apenas os 34 vetores em `probs/` (~110 KB):

```bash
python -m src.05_ensembles
python -m src.06_grid_search_weights
python -m src.05_ensembles   # relê com pesos otimizados
python -m src.07_evaluate
```

Resultado obtido: weighted soft voting com pesos otimizados →
acc = 0.9650, F1 = 0.971487 (artigo: 0.9663 / 0.9725; diferença de
−0.0013 / −0.0010, dentro de ±0.005, atribuível a arredondamento e
versões de biblioteca).

Pesos ótimos encontrados:
DenseNet121 = 0.25, ResNet50 = 0.05, InceptionV3 = 0.05,
MobileNetV2 = 0.55, EfficientNetB2 = 0.10.

Pipeline completo (01–04)
Exige TensorFlow, GPU e os datasets (não versionados). Ordem:

```bash
python -m src.01_split_dataset          # gera Dataset_Split/ (80/10/10)
python -m src.02_train_baseline         # Tabela 1 (11 CNNs, 224×224)
python -m src.03_train_kfold            # Tabela 2 (5-fold, top-5)
python -m src.04_consolidate_kfold --model DenseNet121
python -m src.04_consolidate_kfold --model ResNet50
# ... para os 5 modelos do TOP5_CNNS
```

Observações:

Dataset/, Dataset_Split/ e kvasir-dataset/ não são versionados.
Instruções em data/README_data.md.

Pesos .h5 (4,6 GB) não são versionados (excedem o limite do GitHub).

Hold-out 80/20 do artigo: na prática, o split é gerado em 80/10/10
e val/ + test/ totalizam 20% usados como conjunto de teste/validação.

Resolução 224×224 em todo o pipeline (Seção 2.1).

O script Código-Preprocess.py original (299×299) foi removido por
estar fora do escopo das Tabelas 1–3.

## Status de validação (snapshot atual)

| Item | Status |
|---|---|
| `01_split_dataset.py` | ✅ Testado com o dataset local: 4.000 imagens → 3.200/400/400 |
| `02_train_baseline.py` | ⚠️ Não executado neste ambiente (sem TensorFlow/cv2 para Python 3.15); requer GPU |
| `03_train_kfold.py` | ⚠️ Não executado neste ambiente (sem TensorFlow/cv2 para Python 3.15); requer GPU |
| `04_consolidate_kfold.py` | ✅ Testado com XLSX reais de fold |
| `05_ensembles.py` | ✅ `weighted_soft_voting = 0.9650 / 0.971487` |
| `06_grid_search_weights.py` | ✅ 10.626 combinações; melhor `0.965000 / 0.971487` |
| `07_evaluate.py` | ✅ Gera `results/tabelas_consolidadas.xlsx` |
| `notebooks/Pipeline_Completo.ipynb` | ✅ Atalho 05–07 validado com CWD em `notebooks/` e na raiz |

Os scripts `02_` e `03_` compilam (`py_compile`), mas não foram executados neste ambiente por falta de TensorFlow/cv2 e GPU. Os scripts originais da pesquisa **não são versionados**; a lógica deles está incorporada nos wrappers `01_`–`07_`.

**Ambiente usado na validação rápida:** Python 3.15.2, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, openpyxl 3.1.5. TensorFlow não possui wheel para Python 3.15 neste ambiente, por isso 02/03 não foram executados.

## O que NÃO está aqui

- Dataset Kvasir V1 → [`data/README_data.md`](data/README_data.md)
- Pesos `.h5` → link externo (a definir)
- Multiclasse, color spaces, progressive finetuning e benchmark 60/20/20 → não publicados neste repositório

## Tecnologias

| Componente | Uso |
|---|---|
| TensorFlow/Keras | Treinamento e inferência de CNNs |
| scikit-learn | Métricas, k-fold estratificado, avaliação |
| NumPy | Manipulação de probabilidades/arrays |
| Pandas | Consolidação de resultados e planilhas |
| OpenCV | Leitura/preprocessamento de imagens |
| openpyxl | Leitura/escrita de XLSX |
| Matplotlib/Seaborn | Visualizações/figuras |
| tqdm | Barras de progresso (quando aplicável) |

## Autores e Instituições

- IFMA Grajaú
- UFMA
- IF Baiano

Contato: felipecosta3358@gmail.com

## Licença

[MIT](LICENSE).
