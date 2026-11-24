"""Experimento 2: clasificación por píxel (Tema 7).

  a) Comparación de clasificadores (KNN, SVM-RBF, Random Forest) con todas las
     características.
  b) Ablación por grupos de características con Random Forest.
Evaluación en VALIDACIÓN, a resolución completa, umbral 0.5 + morfología.
"""
import json
import sys
import time

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

import caracteristicas as C
from clasificador_pixel import crear, mapa_probabilidad, muestrear, puntuacion
from datos import DIR_RES, TRAIN, VAL, cargar_imagen, cargar_mascara
from metricas import Acumulador, fmt
from postprocesado import limpiar

POST = dict(r_ap=1, r_ci=3, area_min=100)


def grupos_columnas():
    n = C.NOMBRES
    color = [k for k, c in enumerate(n) if c in
             ("R", "G", "B", "Hcos", "Hsin", "S", "V", "L", "a", "b", "Cr", "Cb", "CrCb")]
    contexto = [k for k, c in enumerate(n) if "_m" in c or "_d" in c]
    textura = [k for k, c in enumerate(n) if c.startswith("LoG") or c in ("grad", "std7")]
    pos = [n.index("y")]
    return {
        "color": color,
        "color+contexto": color + contexto,
        "color+contexto+textura": color + contexto + textura,
        "todas (+posicion y)": color + contexto + textura + pos,
    }


def evaluar(modelo, val, columnas=None, umbral=0.5):
    acc = Acumulador()
    for i, im, gt in val:
        p = mapa_probabilidad(modelo, im, columnas)
        pred = C.ampliar(p, gt.shape) > umbral
        acc.añadir(limpiar(pred, **POST), gt, i)
    return acc.resumen()


def main():
    t0 = time.time()
    X, y, g = muestrear(TRAIN)
    print(f"Muestras: {X.shape}, positivos={y.mean():.2f}  ({time.time()-t0:.0f}s)",
          file=sys.stderr)
    val = [(i, cargar_imagen(i), cargar_mascara(i)) for i in VAL]
    grupos = grupos_columnas()
    todas = grupos["todas (+posicion y)"]
    res = {"clasificadores": {}, "ablacion": {}}

    # a) Comparación de clasificadores. KNN y SVM-RBF no escalan ni a 400k
    #    muestras de entrenamiento ni a predecir millones de píxeles, así que la
    #    comparación se hace en igualdad de condiciones: los tres se entrenan
    #    con el mismo submuestreo de 40k píxeles y se evalúan sobre 5000
    #    píxeles aleatorios por imagen de validación (proporción real de clases).
    rng = np.random.default_rng(1)
    sub = rng.choice(len(y), 40_000, replace=False)
    Xv, yv = [], []
    for i, im, gt in val:
        F = C.caracteristicas_pixel(C.reducir(im))
        m = C.reducir(gt.astype(np.float32)).ravel() > 0.5
        s = rng.choice(len(m), 5000, replace=False)
        Xv.append(F[s][:, todas])
        yv.append(m[s])
    Xv, yv = np.vstack(Xv), np.concatenate(yv)
    for tipo in ("knn", "svm", "rf"):
        t = time.time()
        m = crear(tipo).fit(X[sub][:, todas], y[sub])
        t_fit = time.time() - t
        t = time.time()
        p = puntuacion(m, Xv)
        t_pred = time.time() - t
        prec, rec, _ = precision_recall_curve(yv, p)
        f1 = np.max(2 * prec * rec / np.maximum(prec + rec, 1e-9))
        r = {"auc": float(roc_auc_score(yv, p)), "f1_max": float(f1),
             "seg_entreno": t_fit, "us_por_pixel": 1e6 * t_pred / len(yv)}
        res["clasificadores"][tipo] = r
        print(f"{tipo:4s} AUC={r['auc']:.4f} F1max={r['f1_max']:.3f} "
              f"entreno={t_fit:.1f}s pred={r['us_por_pixel']:.1f}us/px")

    # b) Ablación de características con RF y todas las muestras
    for nombre, cols in grupos.items():
        m = crear("rf").fit(X[:, cols], y)
        r = evaluar(m, val, cols)
        res["ablacion"][nombre] = r
        print(f"RF {nombre:26s} {fmt(r)}")
        if nombre.startswith("todas"):
            imp = sorted(zip(m.feature_importances_, [C.NOMBRES[k] for k in cols]),
                         reverse=True)
            res["importancias"] = [(n, float(v)) for v, n in imp]
            print("  Importancias top 12:", ", ".join(f"{n}={v:.3f}" for v, n in imp[:12]))

    with open(DIR_RES / "exp2_clasificador_pixel.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Total {time.time()-t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
