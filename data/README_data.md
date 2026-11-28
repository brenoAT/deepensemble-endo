# Dados — Kvasir v1

Este repositório **não versiona** os datasets nem os pesos `.h5`.

## Fonte oficial

- **Dataset:** Kvasir v1 (Pogorelov et al., 2017)
- **Link:** https://datasets.simula.no/kvasir/

## Estrutura esperada

Após download/organização, o projeto espera (por convenção):

```text
Dataset/            # dataset binário organizado por classe (não versionado)
Dataset_Split/      # split train/val/test gerado por script (não versionado)
kvasir-dataset/     # fonte original Kvasir (não versionado)
meu_dataset_gastro/ # variante multiclasse experimental (não versionado)
weights/            # pesos .h5 (não versionados)
probs/              # probabilidades .npy/.json (versionadas para reprodução rápida)
```

## Gerar split

O split em pastas é regenerado com:

```bash
python -m src.01_split_dataset --source Dataset --dest Dataset_Split --seed 42
```

> **Nota de reprodução:** o script gera 80/10/10 em pastas (`train/val/test`).
> O artigo reporta hold-out 80/20; na prática, `val + test` correspondem aos 20% de avaliação.
> Veja as Notas de Reprodução no `README.md`.
