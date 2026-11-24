"""Evaluación final sobre el conjunto de TEST (solo se ejecuta al final).

Compara las tres versiones del sistema con los parámetros fijados en
validación, desglosa por escenario y genera figuras cualitativas
(verde = acierto, rojo = falso positivo, azul = falso negativo).
Salida: resultados/tabla_test.md, resultados/test.json, resultados/figuras/test_*.png
"""
import json

import cv2
import numpy as np

import caracteristicas as C
from caracteristicas import indice_cr_cb, suavizar
from datos import DIR_RES, TEST, cargar_imagen, cargar_mascara, escenario
from exp3_regiones import POST_A
from generar_mapas import cargar_prob
from metricas import Acumulador
from postprocesado import limpiar
from sistema import DetectorManzanas

FIG = DIR_RES / "figuras"


def colorear_errores(im, pred, gt):
    out = (im * 0.55).astype(np.uint8)
    out[pred & gt] = (60, 200, 60)
    out[pred & ~gt] = (40, 40, 230)
    out[~pred & gt] = (230, 120, 30)
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    e1 = json.load(open(DIR_RES / "exp1_umbralizacion.json"))
    e3 = json.load(open(DIR_RES / "exp3_regiones.json"))
    det = DetectorManzanas()

    metodos = ["Umbral Cr-Cb + morfología", "Etapa A (RF píxel)", "Etapa A + B (sistema final)"]
    acc = {(m, g): Acumulador() for m in metodos for g in ("todas", "A", "B")}
    ejemplos = {}
    for i in TEST:
        im = cargar_imagen(i)
        gt = cargar_mascara(i)
        prob = C.ampliar(cargar_prob(i), gt.shape)
        preds = {
            metodos[0]: limpiar(indice_cr_cb(suavizar(im)) > e1["t_fijo"], **e1["post"]),
            metodos[1]: limpiar(prob > e3["solo_A"]["umbral"], **POST_A),
            metodos[2]: det.detectar(im, prob),
        }
        for m, p in preds.items():
            acc[(m, "todas")].añadir(p, gt, i)
            acc[(m, escenario(i))].añadir(p, gt, i)
        if i in (24, 55, 84):
            ejemplos[i] = (im, gt, preds)

    res = {f"{m} | {g}": a.resumen() for (m, g), a in acc.items()}
    with open(DIR_RES / "test.json", "w") as f:
        json.dump(res, f, indent=2)

    lineas = ["| Método | Escenario | Precisión | Recall | F1 | IoU | Exactitud | "
              "Recall obj. | Precisión obj. |", "|" + "---|" * 9]
    for g in ("todas", "A", "B"):
        for m in metodos:
            r = res[f"{m} | {g}"]
            lineas.append(f"| {m} | {g} | {r['precision']:.3f} | {r['recall']:.3f} | "
                          f"{r['f1']:.3f} | {r['iou']:.3f} | {r['exactitud']:.4f} | "
                          f"{r['obj_recall']:.3f} | {r['obj_precision']:.3f} |")
    tabla = "\n".join(lineas)
    (DIR_RES / "tabla_test.md").write_text(tabla + "\n")
    print(tabla)

    for i, (im, gt, preds) in ejemplos.items():
        paneles = [cv2.resize(im, (360, 640))]
        for m in metodos:
            p = cv2.resize(colorear_errores(im, preds[m], gt), (360, 640),
                           interpolation=cv2.INTER_NEAREST)
            paneles.append(p)
        cv2.imwrite(str(FIG / f"test_img{i:03d}.png"), np.hstack(paneles))


if __name__ == "__main__":
    main()
