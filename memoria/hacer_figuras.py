"""Figuras de comparación entre versiones para la memoria y la defensa.

Lee resultados/ (JSON y máscaras guardadas por el notebook) y escribe en memoria/figuras/.
Uso, desde la raíz del proyecto:  .venv/bin/python memoria/hacer_figuras.py
"""
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SALIDA = RAIZ / "memoria" / "figuras"

# Un color por versión, siempre el mismo en todas las figuras
C_V1, C_V2, C_V3 = "#257de0", "#f47230", "#00b894"
TEXTO, SUAVE, GRIS = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": SUAVE, "axes.labelcolor": TEXTO, "text.color": TEXTO,
    "xtick.color": SUAVE, "ytick.color": SUAVE, "axes.spines.top": False, "axes.spines.right": False,
})

FINAL = "Etapa A + B (sistema final)"
GRUPOS = ["img 150–165", "img 166–179", "todas"]


def test_json(ruta):
    return json.load(open(ruta))


T = {
    "v1": test_json(RES / "v1_criterio_f1" / "test.json"),
    "v2": test_json(RES / "v2_fbeta" / "test.json"),
    "v3": test_json(RES / "test.json"),
}
E3 = json.load(open(RES / "exp3_regiones.json"))
E3_V1 = json.load(open(RES / "v1_criterio_f1" / "exp3_regiones.json"))


# --------------------------------------------------------------------------------------
# 1. Mismas imágenes de test con las tres versiones
# --------------------------------------------------------------------------------------
def colorear(im, pred, gt):
    out = (im * 0.55).astype(np.uint8)
    out[pred & gt] = (60, 200, 60)      # acierto (verde)
    out[pred & ~gt] = (40, 40, 230)     # falso positivo (rojo)
    out[~pred & gt] = (230, 120, 30)    # falso negativo (azul)
    return out


def mascara(ruta):
    m = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    return m > 0


def figura_versiones(imagenes, nombre, ancho_celda=360):
    carpetas = [("v1", RES / "v1_criterio_f1" / "mascaras_test"),
                ("v2", RES / "v2_fbeta" / "mascaras_test"),
                ("v3", RES / "fiftyone" / "sistema_final")]
    titulos = ["Imagen original", "Versión 1", "Versión 2", "Versión 3"]
    alto_celda = int(ancho_celda * 1280 / 720)
    fig, ejes = plt.subplots(len(imagenes), 4, figsize=(4 * 2.6, len(imagenes) * 2.6 * 1280 / 720 + 0.3))
    ejes = np.atleast_2d(ejes)
    for f, i in enumerate(imagenes):
        im = cv2.imread(str(RAIZ / "dataset_test" / "imagenes" / f"img_{i:03d}.png"))
        gt = mascara(RAIZ / "dataset_test" / "mascaras" / f"img_{i:03d}.png")
        celdas = [im]
        for _, carpeta in carpetas:
            celdas.append(colorear(im, mascara(carpeta / f"img_{i:03d}.png"), gt))
        for c, celda in enumerate(celdas):
            celda = cv2.resize(celda, (ancho_celda, alto_celda), interpolation=cv2.INTER_AREA)
            ejes[f, c].imshow(cv2.cvtColor(celda, cv2.COLOR_BGR2RGB))
            ejes[f, c].set_xticks([]); ejes[f, c].set_yticks([])
            for s in ejes[f, c].spines.values():
                s.set_visible(False)
            if f == 0:
                ejes[f, c].set_title(titulos[c], fontsize=11)
        ejes[f, 0].set_ylabel(f"img {i}", fontsize=11)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.95, bottom=0.01, wspace=0.02, hspace=0.02)
    fig.savefig(SALIDA / nombre, dpi=140, pil_kwargs={"quality": 88})
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 2. F1 por versión: k-fold y test
# --------------------------------------------------------------------------------------
def figura_f1():
    kfold = [E3_V1["A+B"]["cv"]["f1"], E3["A+B"]["cv"]["f1"], E3["v3"]["cv"]["f1"]]
    grupos = ["K-fold\n(100 imágenes)", "Test\nimg 150–165", "Test\nimg 166–179", "Test\nlas 30"]
    datos = {
        "v1": [kfold[0]] + [T["v1"][f"{FINAL} | {g}"]["f1"] for g in GRUPOS],
        "v2": [kfold[1]] + [T["v2"][f"{FINAL} | {g}"]["f1"] for g in GRUPOS],
        "v3": [kfold[2]] + [T["v3"][f"{FINAL} | {g}"]["f1"] for g in GRUPOS],
    }
    colores = {"v1": C_V1, "v2": C_V2, "v3": C_V3}
    nombres = {"v1": "Versión 1 (F1)", "v2": "Versión 2 (F-beta)", "v3": "Versión 3 (permisiva)"}
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(grupos))
    w = 0.26
    for k, (v, vals) in enumerate(datos.items()):
        barras = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=colores[v], label=nombres[v])
        for b, val in zip(barras, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=8.5, color=TEXTO)
    ax.set_xticks(x)
    ax.set_xticklabels(grupos)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("F1 por píxel")
    ax.yaxis.grid(True, color=GRIS, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=9)
    ax.set_title("El mismo sistema, tres puntos de trabajo", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(SALIDA / "12_f1_por_version.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 3. Diagnóstico: cuánta manzana sobrevive a cada paso (versión 2)
# --------------------------------------------------------------------------------------
def figura_diagnostico():
    pasos = ["Tras la máscara\nde cielo y tierra", "Etapa A\n(prob. > 0,5)", "Regiones\ncandidatas", "Regiones aceptadas\npor la Etapa B"]
    buena = [1.000, 0.824, 0.806, 0.767]
    mala = [0.987, 0.205, 0.191, 0.101]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(pasos))
    for vals, col, etiqueta in ((buena, "#008a17", "Imágenes 150–165"), (mala, "#6a4ce2", "Imágenes 166–179")):
        ax.plot(x, vals, color=col, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5)
        ax.text(x[-1] + 0.12, vals[-1], f"{etiqueta}\n{vals[-1]:.2f}".replace(".", ","), color=TEXTO,
                va="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(pasos, fontsize=9)
    ax.set_xlim(-0.2, 4.1)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall de píxeles de manzana")
    ax.yaxis.grid(True, color=GRIS, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Dónde se pierden las manzanas (versión 2)", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(SALIDA / "13_diagnostico_etapas.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 4. Puntos de trabajo en el k-fold, con las tres versiones etiquetadas
# --------------------------------------------------------------------------------------
def figura_puntos():
    rej = E3["v3"]["rejilla"]
    v1 = E3_V1["A+B"]["cv"]
    v2 = E3["A+B"]["cv"]
    v3 = E3["v3"]["cv"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter([g["recall"] for g in rej], [g["precision"] for g in rej], s=22, color="#b5b5b5",
               label="otros umbrales probados", zorder=2)
    ax.axvline(0.90, color=SUAVE, linestyle="--", linewidth=1, zorder=1)
    ax.text(0.9005, 0.78, "recall mínimo 0,90", color=SUAVE, fontsize=8.5, rotation=90, va="top", ha="left")
    # (versión, color, texto, desplazamiento x, desplazamiento y, alineación horizontal, vertical)
    for v, col, txt, dx, dy, ha, va in ((v1, C_V1, "Versión 1", 0.005, -0.004, "left", "center"),
                                        (v2, C_V2, "Versión 2", -0.005, 0.004, "right", "bottom"),
                                        (v3, C_V3, "Versión 3", 0.006, 0.006, "left", "bottom")):
        ax.scatter([v["recall"]], [v["precision"]], s=70, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(v["recall"] + dx, v["precision"] + dy,
                f"{txt}\nP {v['precision']:.2f}  R {v['recall']:.2f}".replace(".", ","),
                fontsize=9, color=TEXTO, ha=ha, va=va)
    ax.set_xlabel("Recall (k-fold)")
    ax.set_ylabel("Precisión (k-fold)")
    ax.set_xlim(0.74, 0.94)
    ax.set_ylim(0.46, 0.84)
    ax.yaxis.grid(True, color=GRIS, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Precisión frente a recall al mover los umbrales", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(SALIDA / "10_puntos_de_trabajo.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 5. Figuras recortadas para las diapositivas de la defensa
# --------------------------------------------------------------------------------------
def figura_versiones_recorte(imagenes, nombre, fraccion=0.62):
    """Como figura_versiones, pero recortando la parte alta de cada imagen (donde están las manzanas)."""
    carpetas = [RES / "v1_criterio_f1" / "mascaras_test", RES / "v2_fbeta" / "mascaras_test",
                RES / "fiftyone" / "sistema_final"]
    titulos = ["Imagen original", "Versión 1", "Versión 2", "Versión 3"]
    alto = int(1280 * fraccion)
    fig, ejes = plt.subplots(len(imagenes), 4, figsize=(4 * 2.4, len(imagenes) * 2.4 * alto / 720 + 0.3))
    ejes = np.atleast_2d(ejes)
    for f, i in enumerate(imagenes):
        im = cv2.imread(str(RAIZ / "dataset_test" / "imagenes" / f"img_{i:03d}.png"))
        gt = mascara(RAIZ / "dataset_test" / "mascaras" / f"img_{i:03d}.png")
        celdas = [im] + [colorear(im, mascara(c / f"img_{i:03d}.png"), gt) for c in carpetas]
        for c, celda in enumerate(celdas):
            celda = cv2.resize(celda[:alto], (480, int(480 * alto / 720)), interpolation=cv2.INTER_AREA)
            ejes[f, c].imshow(cv2.cvtColor(celda, cv2.COLOR_BGR2RGB))
            ejes[f, c].axis("off")
            if f == 0:
                ejes[f, c].set_title(titulos[c], fontsize=12)
        ejes[f, 0].text(-0.04, 0.5, f"img {i}", transform=ejes[f, 0].transAxes, rotation=90, va="center",
                        ha="right", fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.94, bottom=0.01, wspace=0.02, hspace=0.02)
    fig.savefig(SALIDA / nombre, dpi=140, pil_kwargs={"quality": 88})
    plt.close(fig)


def figura_datos(imagenes, nombre):
    """Imagen y máscara de referencia (contorno) de ejemplos del conjunto inicial."""
    fig, ejes = plt.subplots(1, 2 * len(imagenes), figsize=(2.3 * 2 * len(imagenes), 4.2))
    for k, i in enumerate(imagenes):
        im = cv2.imread(str(RAIZ / "dataset_manzanas" / "imagenes" / f"img_{i:03d}.png"))
        gt = mascara(RAIZ / "dataset_manzanas" / "mascaras" / f"img_{i:03d}.png")
        cont, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        con = im.copy()
        cv2.drawContours(con, cont, -1, (255, 0, 255), 3)
        for j, (celda, titulo) in enumerate(((im, f"img {i}"), (con, "máscara de referencia"))):
            ax = ejes[2 * k + j]
            ax.imshow(cv2.cvtColor(cv2.resize(celda, (360, 640), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            ax.axis("off")
            ax.set_title(titulo, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01, wspace=0.03)
    fig.savefig(SALIDA / nombre, dpi=140, pil_kwargs={"quality": 88})
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 6. Mapas de probabilidad de la Etapa A (los que ve la Etapa B)
# --------------------------------------------------------------------------------------
def figura_mapas(ejemplos, nombre, fraccion=0.62, umbral=0.40):
    """ejemplos: lista de (id, carpeta de imágenes, etiqueta). Muestra imagen, mapa y mapa > umbral."""
    alto = int(1280 * fraccion)
    fig, ejes = plt.subplots(len(ejemplos), 3, figsize=(3 * 2.4, len(ejemplos) * 2.4 * alto / 720 + 0.3))
    for f, (i, carpeta, etiqueta) in enumerate(ejemplos):
        im = cv2.imread(str(RAIZ / carpeta / "imagenes" / f"img_{i:03d}.png"))
        p = cv2.imread(str(RES / "prob" / f"img_{i:03d}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        p = cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        celdas = [(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)[:alto], None),
                  (p[:alto], "magma"),
                  ((p > umbral)[:alto].astype(float), "gray")]
        for c, (celda, cmap) in enumerate(celdas):
            ejes[f, c].imshow(celda, cmap=cmap, vmin=0, vmax=1) if cmap else ejes[f, c].imshow(celda)
            ejes[f, c].axis("off")
        ejes[f, 0].text(-0.04, 0.5, etiqueta, transform=ejes[f, 0].transAxes, rotation=90, va="center",
                        ha="right", fontsize=10)
    for c, t in enumerate(["Imagen", "Mapa de probabilidad (Etapa A)", f"Probabilidad > {umbral:.2f}".replace(".", ",")]):
        ejes[0, c].set_title(t, fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.94, bottom=0.01, wspace=0.02, hspace=0.02)
    fig.savefig(SALIDA / nombre, dpi=140, pil_kwargs={"quality": 88})
    plt.close(fig)


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    figura_versiones([152, 160, 172], "11_versiones_test.jpg")
    figura_f1()
    figura_diagnostico()
    figura_puntos()
    figura_versiones_recorte([152, 172], "11b_versiones_recorte.jpg")
    figura_datos([35, 92], "14_ejemplos_datos.jpg")
    figura_mapas([(35, "dataset_manzanas", "img 35 (out-of-fold)"), (152, "dataset_test", "img 152 (test)"),
                  (172, "dataset_test", "img 172 (test)")], "15_mapas_probabilidad.jpg")
    print("Figuras escritas en", SALIDA)
