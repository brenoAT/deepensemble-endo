import os


def contar_imagens(diretorio_raiz):
    # Extensões consideradas como imagem
    extensoes_validas = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')

    total_geral = 0
    detalhes = []

    print(f"\n📂 Analisando diretório: {diretorio_raiz}")
    print("=" * 60)
    print(f"{'PASTA':<40} | {'QTD IMAGENS'}")
    print("-" * 60)

    # os.walk percorre toda a árvore de diretórios
    for root, dirs, files in os.walk(diretorio_raiz):
        # Filtra apenas arquivos que terminam com as extensões de imagem
        imagens_na_pasta = [f for f in files if f.lower().endswith(extensoes_validas)]
        qtd = len(imagens_na_pasta)

        if qtd > 0:
            # Pega apenas o nome das últimas pastas para facilitar a leitura
            nome_pasta = os.path.relpath(root, diretorio_raiz)
            print(f"{nome_pasta:<40} | {qtd}")

            total_geral += qtd

            # Armazena para resumo das classes (opcional)
            classe = os.path.basename(root)
            detalhes.append((classe, qtd))

    print("-" * 60)
    print(f"{'TOTAL GERAL':<40} | {total_geral}")
    print("=" * 60)

    # Resumo rápido se ele encontrar nomes de classes conhecidos
    classes_encontradas = {}
    for pasta, qtd in detalhes:
        nome_classe = os.path.basename(pasta)  # Pega o nome final da pasta (ex: Normal)
        if nome_classe in classes_encontradas:
            classes_encontradas[nome_classe] += qtd
        else:
            classes_encontradas[nome_classe] = qtd

    if len(classes_encontradas) > 0:
        print("\n📊 Resumo Agrupado por Nome da Pasta (Classes):")
        for cls, count in classes_encontradas.items():
            pct = (count / total_geral) * 100 if total_geral > 0 else 0
            print(f"   -> {cls}: {count} imagens ({pct:.1f}%)")


# --- COMO USAR ---
# Mude o caminho abaixo para a pasta que você quer contar
caminho_dataset = "Dataset_Split-T-T"

if os.path.exists(caminho_dataset):
    contar_imagens(caminho_dataset)
else:
    print(f"❌ Erro: A pasta '{caminho_dataset}' não foi encontrada. Verifique o caminho.")