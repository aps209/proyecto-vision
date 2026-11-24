"""Postprocesado de máscaras binarias (Temas 3, 4 y 5).

- Morfología: apertura (elimina ruido), cierre (une fragmentos).
- Relleno de huecos (reconstrucción del fondo desde el borde).
- Filtrado de componentes conexas por área.
- Separación de manzanas pegadas: transformada de distancia + Watershed.
"""
import cv2
import numpy as np
import scipy.ndimage as ndi


def elemento(r):
    """Elemento estructurante circular de radio r."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def apertura(mask, r):
    if r <= 0:
        return mask
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, elemento(r)) > 0


def cierre(mask, r):
    if r <= 0:
        return mask
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, elemento(r)) > 0


def rellenar_huecos(mask):
    """Rellena huecos interiores: inunda el fondo desde el borde de la imagen
    y todo lo que no se alcanza (y no es objeto) es un hueco."""
    m = mask.astype(np.uint8)
    h, w = m.shape
    marco = np.zeros((h + 2, w + 2), np.uint8)
    marco[1:-1, 1:-1] = m
    inund = marco.copy()
    cv2.floodFill(inund, None, (0, 0), 1)
    huecos = inund[1:-1, 1:-1] == 0
    return mask.astype(bool) | huecos


def filtrar_area(mask, area_min=0, area_max=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area = st[:, cv2.CC_STAT_AREA]
    ok = area >= area_min
    if area_max is not None:
        ok &= area <= area_max
    ok[0] = False
    return ok[lab]


def limpiar(mask, r_ap=2, r_ci=2, area_min=60):
    """Secuencia de postprocesado básica."""
    m = apertura(mask, r_ap)
    m = cierre(m, r_ci)
    m = rellenar_huecos(m)
    return filtrar_area(m, area_min)


def separar_watershed(mask, imagen_bgr=None, dist_min_rel=0.5, dist_abs_min=3.0):
    """Separa objetos pegados con la transformada de distancia y Watershed.

    1. Transformada de distancia sobre la máscara.
    2. Marcadores = máximos regionales de la distancia (núcleo de cada manzana):
       zonas donde la distancia es >= dist_min_rel veces el máximo local
       (calculado con una dilatación de la propia distancia).
    3. Watershed sobre la imagen (o sobre -distancia si no hay imagen).
    Devuelve una imagen de etiquetas (0 = fondo).
    """
    m = mask.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    # Máximo local en un entorno proporcional al tamaño de la manzana
    maxloc = cv2.dilate(dist, elemento(7))
    nucleos = (dist >= dist_min_rel * maxloc) & (dist >= dist_abs_min)
    nucleos = cv2.morphologyEx(nucleos.astype(np.uint8), cv2.MORPH_OPEN, elemento(1))
    n, marcadores = cv2.connectedComponents(nucleos, connectivity=8)
    desconocido = (m > 0) & (nucleos == 0)
    marcadores = marcadores + 1
    marcadores[desconocido] = 0
    if imagen_bgr is None:
        relieve = cv2.normalize(-dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        relieve = cv2.cvtColor(relieve, cv2.COLOR_GRAY2BGR)
    else:
        relieve = imagen_bgr
    marcadores = cv2.watershed(relieve, marcadores.astype(np.int32))
    # Marcador 1 = fondo, -1 = línea divisoria; OpenCV puede dejar algún
    # píxel aislado sin etiquetar (0). Solo cuentan los marcadores >= 2.
    et = np.where((marcadores >= 2) & (m > 0), marcadores - 1, 0).astype(np.int32)

    # El Watershed solo debe DIVIDIR la máscara, nunca quitarle píxeles:
    # (a) los objetos sin ningún núcleo (manzanas pequeñas) se conservan
    #     como región propia;
    n_comp, comp = cv2.connectedComponents(m, connectivity=8)
    con_etiqueta = np.zeros(n_comp, bool)
    con_etiqueta[comp[et > 0]] = True
    huerfanos = (~con_etiqueta[comp]) & (m > 0)
    if huerfanos.any():
        _, lab_h = cv2.connectedComponents(huerfanos.astype(np.uint8), connectivity=8)
        et[huerfanos] = lab_h[huerfanos] + et.max()
    # (b) los píxeles de borde o de línea divisoria se asignan a la región más
    #     cercana (transformada de distancia con índices).
    sin = (m > 0) & (et == 0)
    if sin.any():
        _, (iy, ix) = ndi.distance_transform_edt(et == 0, return_indices=True)
        et[sin] = et[iy[sin], ix[sin]]
    return et
