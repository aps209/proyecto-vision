"""Carga del dataset y partición en entrenamiento / validación / test.

Las 100 imágenes son fotogramas consecutivos de un recorrido por la plantación,
así que imágenes vecinas son casi idénticas. Una partición aleatoria pondría
casi-duplicados en entrenamiento y test e inflaría los resultados. Por eso la
partición se hace por BLOQUES CONTIGUOS de 10 imágenes.

Hay dos escenarios:
  A (img 0-65):  árboles adultos con manzanas amarillas, muy densos.
  B (img 66-99): árboles jóvenes con manzanas rojas; al fondo hay árboles
                 con manzanas amarillas que NO están anotadas.
"""
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
DIR_IMG = RAIZ / "dataset_manzanas" / "imagenes"
DIR_MASK = RAIZ / "dataset_manzanas" / "mascaras"
DIR_RES = RAIZ / "resultados"

N_IMAGENES = 100
INICIO_ESCENARIO_B = 66

# Bloques de 10 imágenes consecutivas. Test y validación contienen ambos escenarios.
TEST = list(range(20, 30)) + list(range(50, 60)) + list(range(80, 90))
VAL = list(range(30, 40)) + list(range(90, 100))
TRAIN = [i for i in range(N_IMAGENES) if i not in TEST and i not in VAL]


def bloque(i):
    """Identificador de bloque (para validación cruzada agrupada)."""
    return i // 10


def escenario(i):
    return "A" if i < INICIO_ESCENARIO_B else "B"


def nombre(i):
    return f"img_{i:03d}.png"


def cargar_imagen(i):
    """Imagen BGR uint8 (720x1280)."""
    im = cv2.imread(str(DIR_IMG / nombre(i)), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(DIR_IMG / nombre(i))
    return im


def cargar_mascara(i):
    """Máscara de referencia booleana."""
    m = cv2.imread(str(DIR_MASK / nombre(i)), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(DIR_MASK / nombre(i))
    return m > 127
