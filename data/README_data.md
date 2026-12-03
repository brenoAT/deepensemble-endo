# Dados — Kvasir v1

Este repositório **não versiona** os datasets nem os pesos `.h5`.

## Fonte oficial

- **Dataset:** Kvasir v1 (Pogorelov et al., 2017)
- **Link:** https://datasets.simula.no/kvasir/

## Cenário binário usado nas Tabelas 1–3

- **Total:** 4.000 imagens
- **Classes:** `Normal` = 1.500 (classe 0) e `N_Normal` = 2.500 (classe 1)
- **Resolução de entrada:** 224×224 em todo o pipeline

## Estrutura esperada

Após download/organização, o projeto espera (por convenção):

```text
Dataset/            # dataset binário organizado por classe (não versionado)
Dataset_Split/      # split train/val/test gerado por script (não versionado)
kvasir-dataset/     # fonte original Kvasir (não versionado)
meu_dataset_gastro/ # variante multiclasse experimental (não versionado)
weights/            # pesos .h5 (não versionados)
probs/              # 34 .npy + weights_optimized.json (versionados p/ reprodução rápida)
```

`Dataset/` deve conter uma subpasta por classe:

```text
Dataset/
├── Normal/
└── N_Normal/
```

## Gerar split

O split em pastas é regenerado com:

```bash
python -m src.01_split_dataset --source Dataset --dest Dataset_Split --seed 42
```

Resultado esperado (80/10/10, semente 42):

| Split | Normal | N_Normal | Total |
|---|---:|---:|---:|
| `train` | 1.200 | 2.000 | 3.200 |
| `val` | 150 | 250 | 400 |
| `test` | 150 | 250 | 400 |
| **Total** | **1.500** | **2.500** | **4.000** |

> **Nota de reprodução:** o script gera 80/10/10 em pastas (`train/val/test`).
> O artigo reporta hold-out 80/20; na prática, `val + test` correspondem aos 20% de avaliação.
> Veja as Notas de Reprodução no `README.md`.

## Probabilidades versionadas (`probs/`)

Para reproduzir as Tabelas 2–3 sem treinar:

- `y_test-folds.npy` — rótulos do conjunto de teste do k-fold;
- `{Modelo}_fold{0..4}_test70_probs.npy` — 5 folds × 5 modelos do top-5;
- `weights_optimized.json` — pesos da Eq. 4 encontrados pelo grid search.

Total: 34 arquivos `.npy` + 1 JSON (~110 KB). Arquivos legados (`y_test.npy`, `y_val.npy`, `*_val_probs.npy`, `InceptionV3_multiclass_test_probs.npy`) são mantidos apenas para rastreabilidade e **não** entram nas Tabelas 2–3.
