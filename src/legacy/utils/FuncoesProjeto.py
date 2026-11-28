import cv2
import glob
import matplotlib.pyplot as plt
import numpy as np

def PercorreArquivos(NomeDaPasta):
    '''
    :Definição: Através da biblioteca glob percorre o caminho de cada arquivo dentro de uma pasta
    e o armazena dentro de uma lista seu nome
    :param NomeDaPasta: Nome do diretório
    :return: uma lista contendo todos os nomes dos arquivos
    '''

    CaminhoAqruivos = []
    for arquivo in glob.glob(NomeDaPasta + '/*'):
        CaminhoAqruivos.append(arquivo)

    return CaminhoAqruivos







