"""Preprocesado y características por píxel (Temas 2, 3, 4 y 6).

Todas las características se calculan a media resolución (360x640) por
eficiencia (Tema 3: escalado con interpolación). La predicción se vuelve a
escalar a la resolución original antes de evaluar.
"""
import cv2
import numpy as np

ESCALA = 0.5


def reducir(im, escala=ESCALA):
    return cv2.resize(im, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)


def ampliar(mapa, forma):
    """Reescala un mapa (probabilidad o máscara) a la forma (alto, ancho)."""
    return cv2.resize(mapa.astype(np.float32), (forma[1], forma[0]),
                      interpolation=cv2.INTER_LINEAR)


def suavizar(im):
    """Filtro Gaussiano 5x5 (Tema 3) para reducir ruido del sensor."""
    return cv2.GaussianBlur(im, (5, 5), 0)


def clahe_L(im, clip=2.0, rejilla=8):
    """CLAHE sobre el canal L de Lab (Tema 6) para compensar la iluminación."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(rejilla, rejilla))
    lab[..., 0] = cl.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)


def indice_cr_cb(im):
    """Índice cromático Cr - Cb (Tema 2, espacio YCrCb).

    Las manzanas amarillas tienen Cb muy bajo y las rojas Cr muy alto, mientras
    que hojas, hierba y cielo tienen Cr ~ 125 y Cb ~ 100-110. La diferencia
    Cr - Cb resalta ambos tipos de manzana con un solo canal.
    Devuelve uint8 (valor desplazado +128 y recortado).
    """
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    return np.clip(ycc[..., 1] - ycc[..., 2] + 128, 0, 255).astype(np.uint8)


NOMBRES = []


def caracteristicas_pixel(im_bgr):
    """Matriz (alto*ancho, n_caract) de características por píxel.

    im_bgr debe estar ya a la resolución de trabajo.
    Grupos de características:
      * Color en varios espacios (RGB, HSV, Lab, YCrCb) tras suavizado Gaussiano.
        El tono H es circular, así que se codifica como (cos, sin).
      * Contexto local: media Gaussiana a dos escalas de los canales
        cromáticos y diferencia píxel - entorno (diferencia de Gaussianas).
      * Forma/textura (Tema 4): Laplaciana de la Gaussiana (LoG) de la
        luminancia a dos escalas (las manzanas son "blobs" claros y
        redondeados), magnitud del gradiente de Sobel y desviación típica
        local (las hojas tienen más textura que la piel de la manzana).
      * Posición vertical normalizada (las manzanas del suelo están abajo).
    """
    global NOMBRES
    h, w = im_bgr.shape[:2]
    im = suavizar(im_bgr)
    f = {}
    b, g, r = cv2.split(im.astype(np.float32))
    f["R"], f["G"], f["B"] = r, g, b
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    ang = hsv[..., 0] * (2 * np.pi / 180.0)
    f["Hcos"], f["Hsin"] = np.cos(ang), np.sin(ang)
    f["S"], f["V"] = hsv[..., 1], hsv[..., 2]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    f["L"], f["a"], f["b"] = lab[..., 0], lab[..., 1], lab[..., 2]
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    f["Cr"], f["Cb"] = ycc[..., 1], ycc[..., 2]
    f["CrCb"] = f["Cr"] - f["Cb"]

    # Contexto local (media Gaussiana) y contraste respecto al entorno
    for sigma in (4, 12):
        for c in ("L", "a", "b", "CrCb"):
            m = cv2.GaussianBlur(f[c], (0, 0), sigma)
            f[f"{c}_m{sigma}"] = m
            f[f"{c}_d{sigma}"] = f[c] - m

    # Forma / textura sobre la luminancia
    L = f["L"]
    for sigma in (3, 6):
        Ls = cv2.GaussianBlur(L, (0, 0), sigma)
        f[f"LoG{sigma}"] = (sigma ** 2) * cv2.Laplacian(Ls, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    f["grad"] = cv2.GaussianBlur(np.sqrt(gx ** 2 + gy ** 2), (0, 0), 2)
    m1 = cv2.blur(L, (7, 7))
    m2 = cv2.blur(L * L, (7, 7))
    f["std7"] = np.sqrt(np.maximum(m2 - m1 * m1, 0))
    # Croma índice en LoG: blobs cromáticos (manzana sobre hoja)
    f["LoG_CrCb"] = 9 * cv2.Laplacian(cv2.GaussianBlur(f["CrCb"], (0, 0), 3),
                                      cv2.CV_32F, ksize=3)

    f["y"] = np.repeat((np.arange(h, dtype=np.float32) / h)[:, None], w, axis=1)

    NOMBRES = list(f.keys())
    return np.stack([f[k].ravel() for k in NOMBRES], axis=1).astype(np.float32)
