"""Análisis exploratorio del dataset: figuras para la memoria.

Genera en resultados/figuras/:
  01_hoja_contactos.png   las 100 imágenes con el contorno de la máscara
  02_histograma_crcb.png  distribución de Cr-Cb en manzana vs fondo (por escenario)
  03_mapa_espacial.png    frecuencia de manzana por posición en la imagen
  04_areas.png            distribución del área de las manzanas anotadas
  05_separabilidad.png    AUC de cada canal de color por escenario
"""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from caracteristicas import indice_cr_cb, suavizar
from datos import DIR_RES, N_IMAGENES, cargar_imagen, cargar_mascara, escenario

FIG = DIR_RES / "figuras"


def hoja_contactos():
    tiles = []
    for i in range(N_IMAGENES):
        im = cv2.resize(cargar_imagen(i), (108, 192), interpolation=cv2.INTER_AREA)
        m = cv2.resize(cargar_mascara(i).astype(np.uint8), (108, 192),
                       interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnts, -1, (255, 0, 255), 1)
        cv2.putText(im, str(i), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        tiles.append(im)
    filas = [np.hstack(tiles[r * 10:(r + 1) * 10]) for r in range(10)]
    cv2.imwrite(str(FIG / "01_hoja_contactos.png"), np.vstack(filas))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    hoja_contactos()
    rng = np.random.default_rng(0)
    hist = {e: [np.zeros(256), np.zeros(256)] for e in "AB"}
    espacial = np.zeros((128, 72))
    areas = {"A": [], "B": []}
    canales = "R G B H S V L a b Y Cr Cb CrCb".split()
    muestras = {e: ([], []) for e in "AB"}
    for i in range(N_IMAGENES):
        e = escenario(i)
        im = suavizar(cargar_imagen(i))
        gt = cargar_mascara(i)
        idx = indice_cr_cb(im)
        hist[e][0] += np.bincount(idx[gt], minlength=256)
        hist[e][1] += np.bincount(idx[~gt], minlength=256)
        espacial += cv2.resize(gt.astype(np.float32), (72, 128), interpolation=cv2.INTER_AREA)
        _, _, st, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8))
        areas[e] += list(st[1:, cv2.CC_STAT_AREA])
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab)
        ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
        F = np.dstack([im[..., ::-1], hsv, lab, ycc, idx]).reshape(-1, 13)
        s = rng.choice(len(F), 5000, replace=False)
        muestras[e][0].append(F[s])
        muestras[e][1].append(gt.ravel()[s])

    # Histograma Cr-Cb
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    x = np.arange(256) - 128
    for ax, e, tit in zip(axs, "AB", ("Escenario A (manzanas amarillas)",
                                      "Escenario B (manzanas rojas)")):
        hp, hn = hist[e]
        ax.plot(x, hn / hn.sum(), color="#3a7d44", label="fondo")
        ax.plot(x, hp / hp.sum(), color="#d1495b", label="manzana")
        ax.set_title(tit)
        ax.set_xlabel("Cr − Cb")
        ax.set_xlim(-60, 120)
        ax.legend()
    axs[0].set_ylabel("frecuencia relativa")
    fig.tight_layout()
    fig.savefig(FIG / "02_histograma_crcb.png", dpi=150)
    plt.close(fig)

    # Mapa espacial
    fig, ax = plt.subplots(figsize=(3.2, 5))
    im_ = ax.imshow(espacial / N_IMAGENES, cmap="magma")
    ax.set_title("Frecuencia de manzana\npor posición")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im_, ax=ax, fraction=0.05)
    fig.tight_layout()
    fig.savefig(FIG / "03_mapa_espacial.png", dpi=150)
    plt.close(fig)

    # Áreas
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.logspace(1, 4.3, 40)
    for e, c in (("A", "#e3b505"), ("B", "#d1495b")):
        ax.hist(areas[e], bins=bins, alpha=0.6, color=c, label=f"escenario {e}")
    ax.set_xscale("log")
    ax.set_xlabel("área de la componente (píxeles, resolución original)")
    ax.set_ylabel("nº de componentes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "04_areas.png", dpi=150)
    plt.close(fig)

    # Separabilidad por canal
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ancho = 0.4
    for k, (e, c) in enumerate((("A", "#e3b505"), ("B", "#d1495b"))):
        X = np.vstack(muestras[e][0]).astype(np.float32)
        y = np.concatenate(muestras[e][1])
        auc = [roc_auc_score(y, X[:, j]) for j in range(X.shape[1])]
        auc = [max(a, 1 - a) for a in auc]
        ax.bar(np.arange(len(canales)) + (k - 0.5) * ancho, auc, ancho, color=c,
               label=f"escenario {e}")
    ax.set_xticks(np.arange(len(canales)))
    ax.set_xticklabels(canales)
    ax.set_ylim(0.5, 1)
    ax.set_ylabel("AUC (un solo canal)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "05_separabilidad.png", dpi=150)
    plt.close(fig)

    for e in "AB":
        a = np.array(areas[e])
        print(f"Escenario {e}: {len(a)} manzanas anotadas, área mediana {np.median(a):.0f} px")


if __name__ == "__main__":
    main()
