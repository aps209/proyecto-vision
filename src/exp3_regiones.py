"""Experimento 3: Etapa B (clasificación de regiones candidatas).

Requiere haber ejecutado generar_mapas.py.
  1. Solo Etapa A: umbral sobre el mapa de probabilidad + morfología.
  2. Etapa A + B: candidatas con umbral bajo, Watershed, descriptores,
     Random Forest de regiones (entrenado con los mapas out-of-fold de
     entrenamiento) y refinado del contorno con el mapa de probabilidad.

Todos los umbrales se eligen en VALIDACIÓN con el mismo criterio:
F1 global + F1 medio por imagen. El F1 global lo dominan las imágenes del
escenario A (muchas manzanas); el F1 medio por imagen da el mismo peso a las
del escenario B.
"""
import json
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import caracteristicas as C
from datos import DIR_RES, TRAIN, VAL, cargar_imagen, cargar_mascara
from generar_mapas import cargar_prob
from metricas import Acumulador, fmt
from postprocesado import limpiar
from regiones import candidatas, descriptores, etiquetas_region, mascara_final

POST_A = dict(r_ap=1, r_ci=3, area_min=100)
UMBRALES_CAND = (0.3, 0.4, 0.5, 0.6, 0.7)
UMBRALES_REG = np.round(np.arange(0.2, 0.81, 0.05), 2)
UMBRALES_REF = (0.0, 0.4, 0.5, 0.6)


def criterio(r):
    return r["f1"] + r["f1_macro"]


def cargar_base(ids):
    return [dict(i=i, im=cargar_imagen(i), gt=cargar_mascara(i)) for i in ids]


def preparar(base, umbral_cand):
    for d in base:
        if "prob" not in d:
            d["prob"] = C.ampliar(cargar_prob(d["i"]), d["gt"].shape)
        d["et"] = candidatas(d["prob"], umbral_cand, d["im"])
        d["X"], nombres, d["ids"] = descriptores(d["et"], d["im"], d["prob"])
        d["y"] = etiquetas_region(d["et"], d["ids"], d["gt"])
    return nombres


def evaluar_A(datos, umbral):
    acc = Acumulador()
    for d in datos:
        acc.añadir(limpiar(d["prob"] > umbral, **POST_A), d["gt"], d["i"])
    return acc.resumen()


def evaluar_B(datos, modelo, u_reg, u_ref):
    acc = Acumulador()
    for d in datos:
        acept = []
        if len(d["X"]):
            p = d.setdefault("p_reg", {}).get(id(modelo))
            if p is None:
                p = d["p_reg"][id(modelo)] = modelo.predict_proba(d["X"])[:, 1]
            acept = [k for k, pk in zip(d["ids"], p) if pk >= u_reg]
        acc.añadir(mascara_final(d["et"], acept, d["prob"], u_ref), d["gt"], d["i"])
    return acc.resumen()


def entrenar(tr, con_pesos):
    X = np.vstack([d["X"] for d in tr])
    y = np.concatenate([d["y"] for d in tr])
    w = None
    if con_pesos:
        w = np.concatenate([np.full(len(d["y"]), 1.0 / max(len(d["y"]), 1)) for d in tr])
        w *= len(w) / w.sum()
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  max_features="sqrt", n_jobs=-1,
                                  random_state=0).fit(X, y, sample_weight=w)


def main():
    t0 = time.time()
    res = {"criterio": "f1 + f1_macro (validación)"}
    tr = cargar_base(TRAIN)
    va = cargar_base(VAL)
    preparar(va, UMBRALES_CAND[0])

    # 1. Solo Etapa A
    curva_a = [(float(u), evaluar_A(va, u)) for u in np.arange(0.3, 0.96, 0.05)]
    u_a, r_a = max(curva_a, key=lambda t: criterio(t[1]))
    res["solo_A"] = {"umbral": u_a, "val": r_a}
    print(f"Solo A (umbral={u_a:.2f}) {fmt(r_a)}")

    # 2. Etapa A + B: rejilla de umbrales y variantes
    mejor = None
    res["rejilla"] = []
    for u_c in UMBRALES_CAND:
        nombres = preparar(tr, u_c)
        preparar(va, u_c)
        n = sum(len(d["y"]) for d in tr)
        pos = np.mean(np.concatenate([d["y"] for d in tr]))
        for con_pesos in (False, True):
            modelo = entrenar(tr, con_pesos)
            for u_r in UMBRALES_REG:
                for u_f in UMBRALES_REF:
                    r = evaluar_B(va, modelo, u_r, u_f)
                    conf = dict(umbral_cand=u_c, pesos=con_pesos,
                                umbral_reg=float(u_r), umbral_ref=u_f)
                    res["rejilla"].append({**conf, "f1": r["f1"], "f1_macro": r["f1_macro"]})
                    if mejor is None or criterio(r) > criterio(mejor[1]):
                        mejor = (conf, r, modelo, nombres)
        print(f"  umbral_cand={u_c}: {n} regiones de entrenamiento ({pos:.2f} positivas)"
              f"  [{time.time()-t0:.0f}s]", file=sys.stderr)

    conf, r_b, modelo, nombres = mejor
    res["A+B"] = {**conf, "val": r_b}
    print(f"A+B {conf}\n    {fmt(r_b)}")

    # Ablación de la Etapa B con la configuración elegida
    preparar(va, conf["umbral_cand"])
    abl = {
        "sin clasificador (todas las candidatas)": evaluar_B(va, _TodoSi(), 0.5, conf["umbral_ref"]),
        "clasificador, sin refinado": evaluar_B(va, modelo, conf["umbral_reg"], 0.0),
        "clasificador + refinado": r_b,
    }
    res["ablacion_B"] = abl
    for k, v in abl.items():
        print(f"  {k:40s} {fmt(v)}")

    imp = sorted(zip(modelo.feature_importances_, nombres), reverse=True)
    res["importancias"] = [(n, float(v)) for v, n in imp]
    print("  Importancias top 12:", ", ".join(f"{n}={v:.3f}" for v, n in imp[:12]))

    joblib.dump({"modelo": modelo, "nombres": nombres, **conf},
                DIR_RES / "modelo_regiones.joblib", compress=3)
    with open(DIR_RES / "exp3_regiones.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Total {time.time()-t0:.0f}s", file=sys.stderr)


class _TodoSi:
    """Clasificador trivial que acepta todas las regiones (para la ablación)."""

    def predict_proba(self, X):
        return np.ones((len(X), 2))


if __name__ == "__main__":
    main()
