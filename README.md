# DeepEnsemble-Endo — Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas

[![Artigo](https://img.shields.io/badge/Artigo-Artefactum%20v25i112.002-blue)](#-artigo-publicado)
[![DOI](https://img.shields.io/badge/DOI-10.23900%2Fartefactum.v25i112.002-blue)](https://doi.org/10.23900/artefactum.v25i112.002)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📄 Artigo Publicado

- **Título:** Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas
- **Periódico:** Artefactum, v25i112.002
- **DOI:** [10.23900/artefactum.v25i112.002](https://doi.org/10.23900/artefactum.v25i112.002)
- **Autores:** Breno Augusto Tamanini; Danilo Maia Oliveira; Marcos Raffael Almeida Amorim; Felipe da Costa Mota; José Leal Rodrigues; Genilson Vieira Martins; João Otávio Bandeira Diniz; Luiz Otávio de Oliveira Souza Júnior
- **Contato:** tamaninib@acad.ifma.edu.br

```bibtex
@article{deepensemble_endo_artefactum_v25i112002,
  title   = {Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas},
  author  = {Tamanini, Breno Augusto and Oliveira, Danilo Maia and Amorim, Marcos Raffael Almeida and Mota, Felipe da Costa and Rodrigues, José Leal and Martins, Genilson Vieira and Diniz, João Otávio Bandeira and Souza Júnior, Luiz Otávio de Oliveira},
  journal = {Artefactum},
  volume  = {v25i112.002},
  year    = {2026},
  doi     = {10.23900/artefactum.v25i112.002}
}
```

## Visão Geral

O projeto investiga o uso de **ensembles de Deep Learning** para diagnóstico binário de lesões endoscópicas a partir de imagens do Kvasir v1. A proposta **DeepEnsemble-Endo** combina CNNs pré-treinadas com **Weighted Soft Voting** e **grid search de pesos** (Eq. 4), maximizando F1.

Pipeline (Figura 1 do artigo):

```text
Kvasir v1 -> Pré-processamento/Split -> 11 CNNs (hold-out 80/20, 224x224)
         -> Seleção Top-5 por F1 (Alg. 1) -> K-Fold estratificado (k=5)
         -> Probabilidades por fold/test -> Ensembles (Eqs. 1-3)
         -> Grid Search de pesos (Eq. 4, passo 0.05, Σw=1)
         -> Weighted Soft Voting otimizado (Tabela 3)
```

## Dataset

- **Kvasir v1** (Pogorelov et al., 2017): https://datasets.simula.no/kvasir/
- 4.000 imagens no cenário binário usado no pipeline principal; 2.500 imagens no cenário multiclasse experimental.
- Os dados não são incluídos no repositório. Instruções de download e organização: [`data/README_data.md`](data/README_data.md).

## Método

- **Seção 2.2 — 11 arquiteturas:** DenseNet121, ResNet50, ResNet101, ResNet152, InceptionV3, InceptionResNetV2, MobileNetV2, EfficientNetB0, EfficientNetB1, EfficientNetB2, Xception.
- **Seção 2.3 — Algoritmo 1:** seleção das top-5 CNNs por F1 para avaliação robusta.
- **Seção 2.4 — Ensembles:**
  - **Eq. 1:** Majority/Hard Voting
  - **Eq. 2:** Soft Voting
  - **Eq. 3:** Weighted Soft Voting
  - **Eq. 4:** Grid search de pesos (`step=0.05`, `Σw=1`, busca exaustiva em `[0,1]^4`, `w5 = 1 - soma`)
- **Seção 2.5 — Avaliação:** 7 métricas; k=5 estratificado no protocolo de avaliação robusta.

## Resultados Principais

Tabela 3 — Weighted Soft Voting otimizado:

| | Accuracy | F1 |
|---|---:|---:|
| Artigo | 0.9663 | 0.9725 |
| Reproduzido | **0.9650** | **0.971487** |

A diferença é atribuída a arredondamento, empates no grid e versões de biblioteca. Tabelas 1–3 completas em [`results/`](results/).

## Reprodutibilidade

### Atalho sem treino

`probs/` versiona as 34 probabilidades `.npy` + `weights_optimized.json` (~110 KB) necessárias para reproduzir as Tabelas 2–3 **sem treinar modelos**:

```bash
python -m src.05_ensembles
python -m src.06_grid_search_weights
python -m src.05_ensembles   # relê com os pesos otimizados
python -m src.07_evaluate
```

Pesos ótimos da Eq. 4: DenseNet121 = 0.25, ResNet50 = 0.05, InceptionV3 = 0.05, MobileNetV2 = 0.55, EfficientNetB2 = 0.10.

### Pipeline completo (reprodução do zero)

Exige TensorFlow, GPU e os dados locais (não incluídos). Ordem:

```bash
python -m src.01_split_dataset --source Dataset --dest Dataset_Split --seed 42
python -m src.02_train_baseline --dataset-dir Dataset_Split --img-size 224
python -m src.03_train_kfold --k 5 --img-size 224
python -m src.04_consolidate_kfold --folds-dir .
python -m src.06_grid_search_weights
python -m src.05_ensembles
python -m src.07_evaluate
```

> O split é gerado em 80/10/10; `val/` + `test/` totalizam os 20% do hold-out reportado no artigo.
> `06` roda antes da segunda passada de `05` para que ele leia `probs/weights_optimized.json`.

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
├── probs/                      # .npy versionados; .json gerado pelo grid search
├── results/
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

## Licença

[MIT](LICENSE).
