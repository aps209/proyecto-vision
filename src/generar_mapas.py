"""Genera y guarda los mapas de probabilidad de la Etapa A para las 100 imágenes.

- Imágenes de ENTRENAMIENTO: predicciones "out-of-fold". Se hace validación
  cruzada agrupada por bloques de 10 imágenes: el modelo que predice un bloque
  nunca ha visto ese bloque. Así los mapas de entrenamiento tienen errores
  realistas, y la Etapa B aprende a corregir esos errores.
- Imágenes de VALIDACIÓN y TEST: modelo entrenado con todo el entrenamiento.

Salida: resultados/prob/img_XXX.png (probabilidad * 255, media resolución)
y resultados/modelo_pixel.joblib.
"""
import sys
import time

import cv2
import joblib
import numpy as np

from clasificador_pixel import crear, mapa_probabilidad, muestrear
from datos import DIR_RES, N_IMAGENES, TRAIN, bloque, cargar_imagen, nombre

DIR_PROB = DIR_RES / "prob"


def guardar(i, p):
    cv2.imwrite(str(DIR_PROB / nombre(i)), np.clip(p * 255 + 0.5, 0, 255).astype(np.uint8))


def cargar_prob(i):
    return cv2.imread(str(DIR_PROB / nombre(i)), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def main():
    DIR_PROB.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y, g = muestrear(TRAIN)
    bloques = np.array([bloque(i) for i in g])
    for b in sorted(set(bloques)):
        m = crear("rf").fit(X[bloques != b], y[bloques != b])
        for i in [i for i in TRAIN if bloque(i) == b]:
            guardar(i, mapa_probabilidad(m, cargar_imagen(i)))
        print(f"bloque {b} hecho ({time.time()-t0:.0f}s)", file=sys.stderr)
    m = crear("rf").fit(X, y)
    joblib.dump(m, DIR_RES / "modelo_pixel.joblib", compress=3)
    for i in range(N_IMAGENES):
        if i not in TRAIN:
            guardar(i, mapa_probabilidad(m, cargar_imagen(i)))
    print(f"Total {time.time()-t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
