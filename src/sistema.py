"""Sistema completo de detección de manzanas.

Uso:
    python sistema.py imagen1.png [imagen2.png ...] [--salida carpeta]

Para cada imagen guarda <nombre>_mascara.png (binaria 0/255) y
<nombre>_superpuesta.png (contornos de las manzanas detectadas).

Pipeline:
  Etapa A  (por píxel)  suavizado -> características de color, contexto y
                        textura -> Random Forest -> mapa de probabilidad.
  Etapa B  (por región) umbral bajo -> morfología -> Watershed -> descriptores
                        de forma, color y textura -> Random Forest -> se
                        conservan solo las regiones aceptadas.
Requiere los modelos entrenados en resultados/ (generar_mapas.py y
exp3_regiones.py).
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np

import caracteristicas as C
from clasificador_pixel import mapa_probabilidad
from datos import DIR_RES
from regiones import candidatas, descriptores, mascara_final


class DetectorManzanas:
    def __init__(self, dir_modelos=DIR_RES):
        self.modelo_pixel = joblib.load(Path(dir_modelos) / "modelo_pixel.joblib")
        reg = joblib.load(Path(dir_modelos) / "modelo_regiones.joblib")
        self.modelo_reg = reg["modelo"]
        self.umbral_cand = reg["umbral_cand"]
        self.umbral_reg = reg["umbral_reg"]
        self.umbral_ref = reg["umbral_ref"]

    def probabilidad(self, im_bgr):
        p = mapa_probabilidad(self.modelo_pixel, im_bgr)
        return C.ampliar(p, im_bgr.shape[:2])

    def detectar(self, im_bgr, prob=None):
        """Devuelve la máscara booleana de manzanas a resolución original."""
        if prob is None:
            prob = self.probabilidad(im_bgr)
        et = candidatas(prob, self.umbral_cand, im_bgr)
        X, _, ids = descriptores(et, im_bgr, prob)
        if not len(ids):
            return np.zeros(im_bgr.shape[:2], bool)
        p = self.modelo_reg.predict_proba(X)[:, 1]
        acept = [k for k, pk in zip(ids, p) if pk >= self.umbral_reg]
        return mascara_final(et, acept, prob, self.umbral_ref)


def superponer(im_bgr, mask, color=(255, 0, 255)):
    out = im_bgr.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagenes", nargs="+")
    ap.add_argument("--salida", default="salida")
    args = ap.parse_args()
    det = DetectorManzanas()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    for ruta in args.imagenes:
        im = cv2.imread(ruta, cv2.IMREAD_COLOR)
        if im is None:
            print(f"No se puede leer {ruta}")
            continue
        m = det.detectar(im)
        base = Path(ruta).stem
        cv2.imwrite(str(salida / f"{base}_mascara.png"), m.astype(np.uint8) * 255)
        cv2.imwrite(str(salida / f"{base}_superpuesta.png"), superponer(im, m))
        n = cv2.connectedComponents(m.astype(np.uint8))[0] - 1
        print(f"{ruta}: {n} regiones de manzana, {m.mean() * 100:.2f} % de la imagen")


if __name__ == "__main__":
    main()
