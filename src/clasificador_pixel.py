"""Etapa A: clasificación de píxeles manzana / fondo (Tema 7).

Se entrena un clasificador (KNN, SVM o Random Forest) sobre las
características por píxel de `caracteristicas.py`. El resultado es un mapa de
probabilidad de "manzana" para cada imagen.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import caracteristicas as C
from datos import cargar_imagen, cargar_mascara

N_POS = 3000   # píxeles de manzana muestreados por imagen
N_NEG = 6000   # píxeles de fondo muestreados por imagen


def mascara_reducida(i):
    gt = cargar_mascara(i).astype(np.float32)
    return C.reducir(gt) > 0.5


def muestrear(ids, semilla=0):
    """Construye el conjunto de entrenamiento muestreando píxeles de cada imagen.

    Se muestrean más negativos que positivos, pero no en la proporción real
    (~1:20), para que el clasificador no ignore la clase minoritaria.
    Devuelve X, y, grupos (id de imagen de cada muestra).
    """
    rng = np.random.default_rng(semilla)
    X, y, g = [], [], []
    for i in ids:
        F = C.caracteristicas_pixel(C.reducir(cargar_imagen(i)))
        m = mascara_reducida(i).ravel()
        pos = np.flatnonzero(m)
        neg = np.flatnonzero(~m)
        pos = rng.choice(pos, min(N_POS, len(pos)), replace=False)
        neg = rng.choice(neg, min(N_NEG, len(neg)), replace=False)
        sel = np.concatenate([pos, neg])
        X.append(F[sel])
        y.append(m[sel])
        g.append(np.full(len(sel), i))
    return np.vstack(X), np.concatenate(y), np.concatenate(g)


def crear(tipo="rf", **kw):
    if tipo == "rf":
        return RandomForestClassifier(
            n_estimators=kw.get("n_estimators", 100),
            max_depth=kw.get("max_depth", 18),
            min_samples_leaf=kw.get("min_samples_leaf", 5),
            max_features="sqrt", n_jobs=-1, random_state=0)
    if tipo == "knn":
        return make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=kw.get("k", 15), n_jobs=-1))
    if tipo == "svm":
        return make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", C=kw.get("C", 1.0), gamma="scale",
                                 probability=False, random_state=0))
    raise ValueError(tipo)


def puntuacion(modelo, X):
    """Puntuación de 'manzana' en [0, 1] (probabilidad o decisión SVM escalada)."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    d = modelo.decision_function(X)
    return 1.0 / (1.0 + np.exp(-d))


def mapa_probabilidad(modelo, im_bgr, columnas=None, trozo=200_000):
    """Mapa de probabilidad a resolución de trabajo (media resolución)."""
    peq = C.reducir(im_bgr)
    F = C.caracteristicas_pixel(peq)
    if columnas is not None:
        F = F[:, columnas]
    p = np.concatenate([puntuacion(modelo, F[k:k + trozo])
                        for k in range(0, len(F), trozo)])
    return p.reshape(peq.shape[:2]).astype(np.float32)
