"""Métricas de evaluación (Tema 5, diapositivas 114-124).

- A nivel de píxel: matriz de confusión, exactitud, precisión, recall,
  especificidad, FPR, F1 (= Dice) e IoU (índice de Jaccard).
- A nivel de objeto (manzana = componente conexa de la máscara):
  una manzana de referencia se considera detectada si al menos el 50 % de sus
  píxeles está cubierto por la predicción; una región predicha es un falso
  positivo si menos del 50 % de sus píxeles cae sobre manzana real.
"""
import cv2
import numpy as np


def confusion(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size - tp - fp - fn)
    return tp, fp, fn, tn


def metricas_desde_confusion(tp, fp, fn, tn):
    div = lambda a, b: a / b if b > 0 else 0.0
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "exactitud": div(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "especificidad": div(tn, tn + fp),
        "fpr": div(fp, fp + tn),
        "f1": div(2 * precision * recall, precision + recall),
        "iou": div(tp, tp + fp + fn),
    }


def metricas_pixel(pred, gt):
    return metricas_desde_confusion(*confusion(pred, gt))


def _componentes(mask):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return n - 1, lab


def conteo_objetos(pred, gt, cobertura=0.5):
    """Devuelve (gt_detectadas, gt_total, pred_correctas, pred_total)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    n_gt, lab_gt = _componentes(gt)
    n_pr, lab_pr = _componentes(pred)
    if n_gt:
        area_gt = np.bincount(lab_gt.ravel(), minlength=n_gt + 1)[1:]
        cub_gt = np.bincount(lab_gt[pred], minlength=n_gt + 1)[1:]
        det = int(np.count_nonzero(cub_gt >= cobertura * area_gt))
    else:
        det = 0
    if n_pr:
        area_pr = np.bincount(lab_pr.ravel(), minlength=n_pr + 1)[1:]
        cub_pr = np.bincount(lab_pr[gt], minlength=n_pr + 1)[1:]
        ok = int(np.count_nonzero(cub_pr >= cobertura * area_pr))
    else:
        ok = 0
    return det, n_gt, ok, n_pr


class Acumulador:
    """Acumula métricas sobre un conjunto de imágenes.

    Las métricas de píxel se dan de dos formas: 'micro' (sumando la matriz de
    confusión de todas las imágenes) y 'macro' (media de las métricas por imagen).
    """

    def __init__(self):
        self.conf = np.zeros(4, dtype=np.int64)
        self.por_imagen = []
        self.obj = np.zeros(4, dtype=np.int64)

    def añadir(self, pred, gt, ident=None):
        c = confusion(pred, gt)
        self.conf += c
        m = metricas_desde_confusion(*c)
        m["id"] = ident
        self.por_imagen.append(m)
        self.obj += conteo_objetos(pred, gt)

    def resumen(self):
        r = metricas_desde_confusion(*self.conf)
        for k in ("f1", "iou"):
            r[k + "_macro"] = float(np.mean([m[k] for m in self.por_imagen]))
        det, n_gt, ok, n_pr = self.obj
        r["obj_recall"] = det / n_gt if n_gt else 0.0
        r["obj_precision"] = ok / n_pr if n_pr else 0.0
        r["obj_gt"] = int(n_gt)
        r["obj_pred"] = int(n_pr)
        return r


def fmt(r):
    return ("P={precision:.3f} R={recall:.3f} F1={f1:.3f} IoU={iou:.3f} "
            "Acc={exactitud:.4f} | F1mac={f1_macro:.3f} | "
            "objR={obj_recall:.3f} objP={obj_precision:.3f} "
            "(gt={obj_gt}, pred={obj_pred})").format(**r)
