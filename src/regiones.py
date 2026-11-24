"""Etapa B: regiones candidatas y sus descriptores (Temas 4, 5 y 6).

A partir del mapa de probabilidad de la Etapa A se obtienen regiones
candidatas (umbral bajo -> alta sensibilidad), se separan las manzanas pegadas
con Watershed y se describe cada región con:
  * Geometría (momentos, Tema 6): área, perímetro, circularidad, solidez,
    excentricidad (momentos centrales de inercia), extensión, Hu1 y Hu2.
  * Color medio y dispersión en HSV/Lab/YCrCb, y contraste con un anillo
    alrededor de la región.
  * Textura: histograma LBP uniforme (Tema 6) y nitidez (varianza de la
    Laplaciana, Tema 4): las manzanas del árbol de detrás salen más borrosas.
  * Probabilidad media/máxima de la Etapa A.
  * Posición en la imagen.
  * Contexto de imagen: tamaño y color de la región RELATIVOS a la mediana de
    las candidatas de esa imagen (las manzanas de los árboles del fondo son
    más pequeñas que las del árbol de delante).
Con ellos se entrena un clasificador de regiones (Tema 7).
"""
import cv2
import numpy as np
import scipy.ndimage as ndi
from skimage.feature import local_binary_pattern

import caracteristicas as C
from postprocesado import elemento, limpiar, rellenar_huecos, separar_watershed

LBP_P, LBP_R = 8, 1
N_LBP = LBP_P + 2
A_ROJO = 135  # a* (OpenCV, 128 = neutro) a partir del cual una región es rojiza


def candidatas(prob_full, umbral, im_bgr=None, post=None, separar=True):
    """Etiquetas de regiones candidatas a resolución completa."""
    post = post or dict(r_ap=1, r_ci=2, area_min=60)
    m = limpiar(prob_full > umbral, **post)
    if separar:
        return separar_watershed(m, im_bgr)
    return cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[1]


def _canales(im_bgr):
    im = C.suavizar(im_bgr)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ang = hsv[..., 0] * (2 * np.pi / 180)
    return {
        "Hcos": np.cos(ang), "Hsin": np.sin(ang), "S": hsv[..., 1], "V": hsv[..., 2],
        "L": lab[..., 0], "a": lab[..., 1], "b": lab[..., 2],
        "Cr": ycc[..., 1], "Cb": ycc[..., 2], "CrCb": ycc[..., 1] - ycc[..., 2],
    }


def descriptores(etiquetas, im_bgr, prob_full):
    """Devuelve (matriz n_regiones x n_descriptores, lista de nombres, ids)."""
    h, w = etiquetas.shape
    n = int(etiquetas.max())
    if n == 0:
        return np.zeros((0, 0), np.float32), [], []
    can = _canales(im_bgr)
    gris = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gris, cv2.CV_32F, ksize=3)
    lbp = local_binary_pattern(gris, LBP_P, LBP_R, method="uniform").astype(np.int32)
    cajas = ndi.find_objects(etiquetas)

    filas, ids = [], []
    nombres = None
    margen = 6
    for k, caja in enumerate(cajas, start=1):
        if caja is None:
            continue
        # Recorte alrededor de la región (más rápido que trabajar en toda la imagen)
        y0, y1, x0, x1 = caja[0].start, caja[0].stop, caja[1].start, caja[1].stop
        y0m, y1m = max(0, y0 - margen), min(h, y1 + margen)
        x0m, x1m = max(0, x0 - margen), min(w, x1 + margen)
        reg = etiquetas[y0m:y1m, x0m:x1m] == k
        area = int(reg.sum())
        if area < 20:
            continue
        anillo = cv2.dilate(reg.astype(np.uint8), elemento(4)).astype(bool) & ~reg
        d = {}
        # --- Geometría (contorno y momentos)
        cnts, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(cnt, True)
        hull = cv2.convexHull(cnt)
        a_hull = max(cv2.contourArea(hull), 1.0)
        mom = cv2.moments(reg.astype(np.uint8), binaryImage=True)
        mu20, mu02, mu11 = mom["mu20"] / area, mom["mu02"] / area, mom["mu11"] / area
        delta = np.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)
        l1, l2 = (mu20 + mu02 + delta) / 2, (mu20 + mu02 - delta) / 2
        hu = cv2.HuMoments(mom).ravel()
        d["area"] = np.log(area)
        d["circularidad"] = 4 * np.pi * area / max(per ** 2, 1)
        d["solidez"] = area / a_hull
        d["excentricidad"] = np.sqrt(max(1 - l2 / l1, 0)) if l1 > 0 else 0
        d["extension"] = area / float((y1 - y0) * (x1 - x0))
        d["hu1"] = -np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-12)
        d["hu2"] = -np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-12)
        # --- Color dentro y contraste con el anillo
        for c, arr in can.items():
            sub = arr[y0m:y1m, x0m:x1m]
            v = sub[reg]
            d[c + "_media"] = v.mean()
            d[c + "_std"] = v.std()
            if c in ("L", "a", "b", "CrCb", "S"):
                d[c + "_contraste"] = v.mean() - (sub[anillo].mean() if anillo.any() else v.mean())
        # --- Textura y nitidez
        hist = np.bincount(lbp[y0m:y1m, x0m:x1m][reg], minlength=N_LBP)[:N_LBP] / area
        for j in range(N_LBP):
            d[f"lbp{j}"] = hist[j]
        d["nitidez"] = np.log1p(lap[y0m:y1m, x0m:x1m][reg].var())
        # --- Probabilidad de la Etapa A
        pr = prob_full[y0m:y1m, x0m:x1m][reg]
        d["prob_media"], d["prob_max"] = pr.mean(), pr.max()
        # --- Posición
        d["cx"] = (x0 + x1) / 2 / w
        d["cy"] = (y0 + y1) / 2 / h
        if nombres is None:
            nombres = list(d.keys())
        filas.append([d[c] for c in nombres])
        ids.append(k)

    X = np.array(filas, np.float32)
    # --- Contexto de imagen: valores relativos a la mediana de las candidatas
    #     y descriptores globales de la imagen (mediana de las candidatas y
    #     proporción de candidatas rojas): permiten distinguir si la imagen es
    #     de un árbol con manzanas rojas, en cuyo caso las amarillas son del fondo.
    if len(X):
        for c in ("area", "a_media", "b_media", "CrCb_media", "nitidez"):
            j = nombres.index(c)
            med = np.median(X[:, j])
            X = np.column_stack([X, X[:, j] - med, np.full(len(X), med)])
            nombres = nombres + [c + "_rel", c + "_img"]
        frac_rojas = np.mean(X[:, nombres.index("a_media")] > A_ROJO)
        X = np.column_stack([X, np.full(len(X), np.log(len(X))),
                             np.full(len(X), frac_rojas)])
        nombres = nombres + ["log_n_candidatas", "frac_rojas_img"]
    return X, nombres, ids


def etiquetas_region(etiquetas, ids, gt, cobertura=0.5):
    """Etiqueta de entrenamiento: 1 si >= 50 % de la región cae en manzana real."""
    n = int(etiquetas.max())
    area = np.bincount(etiquetas.ravel(), minlength=n + 1)
    dentro = np.bincount(etiquetas[gt], minlength=n + 1)
    return np.array([dentro[k] >= cobertura * area[k] for k in ids], bool)


def mascara_desde(etiquetas, ids_aceptados):
    acept = np.zeros(int(etiquetas.max()) + 1, bool)
    acept[list(ids_aceptados)] = True
    return acept[etiquetas]


def mascara_final(etiquetas, ids_aceptados, prob_full, umbral_refinado):
    """Máscara final: regiones aceptadas, refinadas con el mapa de probabilidad.

    El clasificador de regiones decide QUÉ regiones son manzana; el contorno
    exacto se ajusta conservando solo los píxeles de esas regiones con
    probabilidad >= umbral_refinado, y rellenando los huecos que queden.
    """
    m = mascara_desde(etiquetas, ids_aceptados)
    if umbral_refinado > 0:
        m &= prob_full >= umbral_refinado
        m = rellenar_huecos(m)
    return m
