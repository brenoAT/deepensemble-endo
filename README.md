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
- 4.000 imagens no cenário binário usado no pipeline principal; 2.500 imagens no cenário multiclasse experimental.
- Instruções de download/organização: [`data/README_data.md`](data/README_data.md).

```text
Dataset/            # dataset binário organizado por classe (não versionado)
Dataset_Split/      # split train/val/test gerado por script (não versionado)
kvasir-dataset/     # fonte original Kvasir (não versionado)
```

As três pastas acima estão listadas no `.gitignore`. `meu_dataset_gastro/` e `weights/` também **não são versionados**.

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

Resultado principal (Tabela 3, Weighted Soft Voting otimizado):

| Ensemble | Accuracy | F1 |
|---|---:|---:|
| Weighted Soft Voting (otimizado) | **0.9663** | **0.9725** |

> Demais valores e métricas completas: consultar [`results/tabela3_ensembles.xlsx`](results/tabela3_ensembles.xlsx) após execução, ou executar o atalho de reprodutibilidade abaixo.

## Reprodutibilidade em segundos ⚡

O diretório `probs/` versiona as probabilidades necessárias para reproduzir as Tabelas 2-3 **sem treinar modelos**:

- 34 arquivos `.npy` + `weights_optimized.json` (após grid search) ≈ 120 KB
- Execução rápida:

```bash
python -m src.05_ensembles
python -m src.06_grid_search_weights
python -m src.05_ensembles
python -m src.07_evaluate
```

Isso recalcula os ensembles, otimiza pesos pela Eq. 4 e gera `results/tabela3_ensembles.xlsx`.

## Estrutura do Projeto

```text
.
├── configs/
│   └── experiment_config.py
├── data/
│   └── README_data.md
├── docs/
│   ├── AUDIT_pre_migracao.md
│   └── Ensembles de Deep Learning no Diagnóstico de Lesões Endoscópicas.pdf
├── notebooks/
│   └── Pipeline_Completo.ipynb
├── probs/                      # .npy versionados; .json gerado pelo grid search
├── results/
│   └── figures/
├── src/
│   ├── 01_split_dataset.py
│   ├── 02_train_baseline.py
│   ├── 03_train_kfold.py
│   ├── 04_consolidate_kfold.py
│   ├── 05_ensembles.py
│   ├── 06_grid_search_weights.py
│   ├── 07_evaluate.py
│   └── legacy/
│       ├── archive/
│       ├── experiments/
│       └── utils/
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

## Como rodar

Ordem completa (reprodução do zero):

```bash
python -m src.01_split_dataset --source Dataset --dest Dataset_Split --seed 42
python -m src.02_train_baseline --dataset-dir Dataset_Split --img-size 224
python -m src.03_train_kfold --k 5 --img-size 224
python -m src.04_consolidate_kfold --folds-dir . --output results/tabela2_kfold_top5.xlsx
python -m src.06_grid_search_weights
python -m src.05_ensembles
python -m src.07_evaluate
```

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

## O que NÃO está aqui

- Dataset Kvasir V1 → [`data/README_data.md`](data/README_data.md)
- Pesos `.h5` → link externo (a definir)
- Multiclasse, color spaces, progressive finetuning, benchmark 60/20/20 → `src/legacy/experiments/`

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
