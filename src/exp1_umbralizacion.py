"""Experimento 1: líneas base por umbralización y clustering (Tema 5).

Sobre el índice cromático Cr - Cb se comparan:
  1. Otsu por imagen (umbral global automático).
  2. Umbral fijo aprendido en entrenamiento (barrido que maximiza F1).
  3. Umbralización adaptativa (media local) sobre Cr - Cb.
  4. K-means (k=3) sobre los canales a*, b* de Lab, eligiendo el cluster
     con mayor Cr - Cb medio como "manzana".
Cada método se evalúa sin y con postprocesado morfológico.
Los parámetros se eligen en VALIDACIÓN; el test solo se usa en la tabla final.
"""
import json
import sys

import cv2
import numpy as np

from caracteristicas import indice_cr_cb, suavizar
from datos import DIR_RES, TRAIN, VAL, cargar_imagen, cargar_mascara
from metricas import Acumulador, fmt
from postprocesado import limpiar


def otsu(idx):
    _, m = cv2.threshold(idx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m > 0


def umbral_fijo(idx, t):
    return idx > t


def adaptativo(idx, bloque=51, c=-12):
    m = cv2.adaptiveThreshold(idx, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY, bloque, c)
    return m > 0


def kmeans_ab(im, k=3):
    peq = cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(peq, cv2.COLOR_BGR2Lab)
    datos = lab[..., 1:].reshape(-1, 2).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centros = cv2.kmeans(datos, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # Asignar cada píxel (a resolución completa) al centro más próximo
    lab_full = cv2.cvtColor(im, cv2.COLOR_BGR2Lab)[..., 1:].astype(np.float32)
    d = ((lab_full[..., None, :] - centros[None, None]) ** 2).sum(-1)
    etiq = d.argmin(-1)
    # Cluster de manzana: el de mayor a* + b* (más rojo/amarillo)
    c_manz = int(np.argmax(centros[:, 0] + centros[:, 1]))
    return etiq == c_manz


def cargar(ids):
    datos = []
    for i in ids:
        im = suavizar(cargar_imagen(i))
        datos.append((i, im, indice_cr_cb(im), cargar_mascara(i)))
    return datos


def evaluar(datos, fn, post=None):
    acc = Acumulador()
    for i, im, idx, gt in datos:
        p = fn(im, idx)
        if post is not None:
            p = limpiar(p, **post)
        acc.añadir(p, gt, i)
    return acc.resumen()


def main():
    print("Cargando...", file=sys.stderr)
    tr = cargar(TRAIN)
    va = cargar(VAL)

    # Umbral fijo: barrido en entrenamiento con histogramas acumulados
    h_pos = np.zeros(256)
    h_neg = np.zeros(256)
    for _, _, idx, gt in tr:
        h_pos += np.bincount(idx[gt], minlength=256)
        h_neg += np.bincount(idx[~gt], minlength=256)
    tp = np.cumsum(h_pos[::-1])[::-1]   # tp[t] = píxeles positivos con idx >= t
    fp = np.cumsum(h_neg[::-1])[::-1]
    f1 = 2 * tp / (tp + fp + h_pos.sum())
    t_fijo = int(np.argmax(f1)) - 1     # idx > t  <=>  idx >= t+1
    print(f"Umbral fijo aprendido (Cr-Cb+128): {t_fijo}  F1 train={f1.max():.3f}")
    np.save(DIR_RES / "histogramas_crcb.npy", np.stack([h_pos, h_neg]))

    # Postprocesado: rejilla pequeña sobre validación, con el umbral fijo
    mejor = None
    for r_ap in (0, 1, 2, 3):
        for r_ci in (0, 2, 4):
            for amin in (0, 50, 150):
                post = dict(r_ap=r_ap, r_ci=r_ci, area_min=amin)
                r = evaluar(va, lambda im, idx: umbral_fijo(idx, t_fijo), post)
                if mejor is None or r["f1"] > mejor[0]["f1"]:
                    mejor = (r, post)
    post = mejor[1]
    print("Mejor postprocesado (val):", post)

    metodos = {
        "otsu": lambda im, idx: otsu(idx),
        "umbral_fijo": lambda im, idx: umbral_fijo(idx, t_fijo),
        "adaptativo": lambda im, idx: adaptativo(idx),
        "kmeans_ab": lambda im, idx: kmeans_ab(im),
    }
    res = {"t_fijo": t_fijo, "post": post, "val": {}}
    for nombre, fn in metodos.items():
        for con_post in (False, True):
            clave = nombre + ("+morf" if con_post else "")
            r = evaluar(va, fn, post if con_post else None)
            res["val"][clave] = r
            print(f"{clave:22s} {fmt(r)}")
    with open(DIR_RES / "exp1_umbralizacion.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    DIR_RES.mkdir(exist_ok=True)
    main()
