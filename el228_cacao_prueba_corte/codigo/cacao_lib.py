"""
cacao_lib.py - Segmentacion y extraccion de caracteristicas de granos de cacao
(prueba de corte). Lo usan entrenar_cacao.py y demo_webcam.py.

Curso EL228 - Procesamiento Avanzado de Senales e Imagenes (UPC)

Temas del curso aplicados:
  - Submuestreo / resolucion   -> reduccion de la imagen antes de procesar
  - Mejora espacial            -> filtro gaussiano, Sobel, Laplaciano, black-hat
  - Color                      -> RGB (medias/varianzas, como trainClassifierSVM.m), HSV y CIELab
  - Binarizacion               -> Otsu sobre la distancia de color al fondo
  - Morfologia y etiquetado    -> apertura/cierre, componentes conexas, relleno de huecos
  - Geometria / centro de masa -> excentricidad, circularidad, solidez, relacion de aspecto
"""

import os
import re

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

# --------------------------------------------------------------------------
# Clases del dataset (Santos et al., 2019) -> nombre en espanol y grupo
# Se reconocen por palabras clave para tolerar nombres en ingles o portugues.
# --------------------------------------------------------------------------
LADO_NORM = 256   # tamano al que se lleva cada grano antes de medirlo
VERSION = "1.1"   # cambia si se modifican las caracteristicas (invalida la cache)

GRUPOS_ORDEN = [
    "Entero (sano)",
    "Bien fermentado",
    "Parcialmente fermentado",
    "No fermentado (violeta)",
    "Pizarroso",
    "Blanco",
    "No fermentado",
    "Defectuoso",
    # Calibre (dataset E-Cocoa)
    "Grande", "Mediano", "Pequeño", "Rechazado",
]


def interpretar_clase(nombre):
    """Devuelve (nombre_es, grupo, estructura) a partir del nombre de la carpeta."""
    n = nombre.lower().replace("_", " ").replace("-", " ")
    n = re.sub(r"^\d+\s*", "", n)

    # Dataset "Cocoa Beans" (Kaggle): granos enteros, vista exterior
    if re.search(r"unferment|no ferment|sin ferment", n):
        return "No fermentado", "No fermentado", None
    if re.search(r"^ferment|fermented cocoa", n):
        return "Fermentado", "Bien fermentado", None
    if re.search(r"whole|entero", n):
        return "Entero", "Entero (sano)", None
    if re.search(r"fraction|fracci", n):
        return "Fraccion", "Defectuoso", None
    if re.search(r"broken|partido", n):
        return "Partido", "Defectuoso", None
    # Dataset E-Cocoa: calibre por tamano
    for clave, es in (("large", "Grande"), ("medium", "Mediano"), ("small", "Pequeño"), ("reject", "Rechazado")):
        if re.search(clave, n):
            return es, es, None

    # Defectos (no dependen de la estructura interna)
    if re.search(r"mold|mofad|mofo|mouldy|moho", n):
        return "Mohoso", "Defectuoso", None
    if re.search(r"flat|achat|plano|aplan", n):
        return "Aplanado", "Defectuoso", None
    if re.search(r"britt|quebr|broken|partid", n):
        return "Quebradizo", "Defectuoso", None
    if re.search(r"agglut|aglut|clump|germin", n):
        return "Aglutinado", "Defectuoso", None

    # Estructura interna del cotiledon
    if re.search(r"compart", n):
        est = "Compartimentado"
    elif re.search(r"plat|placa|lamin|compact", n):
        est = "En placa"
    else:
        est = None

    # Color del corte (el orden importa: "parcialmente violeta" antes que "violeta")
    if re.search(r"partial|parcial", n):
        color, grupo = "parcialmente violeta", "Parcialmente fermentado"
    elif re.search(r"purpl|violet|violac|roxo|roxa", n):
        color, grupo = "violeta", "No fermentado (violeta)"
    elif re.search(r"slat|ardos|pizarr|ard[oó]sia", n):
        color, grupo = "pizarroso", "Pizarroso"
    elif re.search(r"white|branc|blanc", n):
        color, grupo = "blanco", "Blanco"
    elif re.search(r"brown|marr|pard|castan", n):
        color, grupo = "pardo", "Bien fermentado"
    else:
        return nombre, nombre, est

    nombre_es = f"{est} {color}" if est else color.capitalize()
    return nombre_es, grupo, est


# --------------------------------------------------------------------------
# Lectura y escritura de imagenes
# cv2.imread/imwrite fallan en Windows si la ruta tiene tildes, enes u otros
# caracteres no ASCII; por eso se leen los bytes con numpy y se decodifican.
# --------------------------------------------------------------------------
def leer_imagen(ruta):
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
    except OSError:
        return None
    if datos.size == 0:
        return None
    img = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:                      # p. ej. TIFF de 16 bits
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                        # PNG con transparencia: fondo blanco
        alfa = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * alfa + 255 * (1 - alfa)).astype(np.uint8)
    return img


def guardar_imagen(ruta, img):
    ext = os.path.splitext(ruta)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(ruta)
    return ok


# --------------------------------------------------------------------------
# Segmentacion
# --------------------------------------------------------------------------
def reducir(img, max_lado):
    """Submuestreo: limita el lado mayor para procesar rapido."""
    h, w = img.shape[:2]
    f = max_lado / max(h, w)
    if f < 1:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return img


def _rellenar(mascara):
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lleno = np.zeros_like(mascara)
    cv2.drawContours(lleno, contornos, -1, 255, thickness=cv2.FILLED)
    return lleno


def mapa_distancia_fondo(img):
    """Distancia de color (CIELab) de cada pixel al color del fondo.
    El fondo se estima con la mediana de una franja del borde de la imagen."""
    suave = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(suave, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(3, int(0.04 * min(h, w)))
    borde = np.concatenate([
        lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3),
    ])
    fondo = np.median(borde, axis=0)
    dist = np.linalg.norm(lab - fondo, axis=2)
    return cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def binarizar(img, umbral=0):
    """Imagen binaria del/los granos. umbral=0 usa Otsu."""
    dist = mapa_distancia_fondo(img)
    if umbral > 0:
        _, bw = cv2.threshold(dist, umbral, 255, cv2.THRESH_BINARY)
    else:
        _, bw = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(3, int(round(min(img.shape[:2]) * 0.012)) | 1)
    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, ee)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, ee, iterations=2)
    return _rellenar(bw)


def segmentar_un_grano(img):
    """Para el dataset: una imagen = un grano. Devuelve la mascara del componente mayor."""
    bw = binarizar(img)
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((etiq == i) * 255).astype(np.uint8)


def segmentar_varios(img, area_min_frac=0.002, umbral=0):
    """Para la camara: varios granos. Devuelve una lista de (mascara, bbox)."""
    bw = binarizar(img, umbral)
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    h, w = bw.shape
    area_min = area_min_frac * h * w
    granos = []
    for i in range(1, n):
        x, y, bw_, bh, area = stats[i]
        if area < area_min:
            continue
        if x == 0 or y == 0 or x + bw_ >= w or y + bh >= h:
            continue  # toca el borde: grano incompleto
        granos.append(((etiq == i).astype(np.uint8) * 255, (x, y, bw_, bh)))
    return granos, bw


# --------------------------------------------------------------------------
# Caracteristicas
# --------------------------------------------------------------------------
def _excentricidad(mascara):
    m = cv2.moments(mascara, binaryImage=True)
    if m["m00"] == 0:
        return 0.0
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    c = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1, l2 = (mu20 + mu02) / 2 + c, (mu20 + mu02) / 2 - c
    return float(np.sqrt(max(0.0, 1 - l2 / l1))) if l1 > 0 else 0.0


def caracteristicas(img, mascara, con_tamano=False):
    """Calcula el vector de caracteristicas de un grano (dict ordenado).
    Por defecto no incluye tamano absoluto (area en pixeles) para que el modelo
    funcione a otra distancia de camara (la webcam). Con con_tamano=True se
    agregan medidas en pixeles: solo sirven si todas las imagenes se tomaron a
    la misma distancia (p. ej. para clasificar por calibre)."""
    ys, xs = np.nonzero(mascara)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tam = {}
    if con_tamano:
        c0, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (_, _), (w0, h0), _ = cv2.minAreaRect(max(c0, key=cv2.contourArea))
        tam = {"tam_area_px": float(len(xs)), "tam_largo_px": float(max(w0, h0)),
               "tam_ancho_px": float(min(w0, h0))}
    m = mascara[y0:y1, x0:x1]
    rec = img[y0:y1, x0:x1]
    # Normalizacion de escala: el grano siempre se analiza con el mismo tamano,
    # asi la textura (Sobel, GLCM) es comparable entre el dataset y la webcam.
    esc = LADO_NORM / max(m.shape)
    nuevo = (max(1, int(round(m.shape[1] * esc))), max(1, int(round(m.shape[0] * esc))))
    rec = cv2.resize(rec, nuevo, interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_LINEAR)
    m = cv2.resize(m, nuevo, interpolation=cv2.INTER_NEAREST) > 0
    f = {}

    # ---------------- Forma (geometria) ----------------
    area = float(m.sum())
    cont, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cont, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    casco = cv2.convexHull(c)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    f["forma_circularidad"] = 4 * np.pi * area / per ** 2 if per > 0 else 0.0
    f["forma_excentricidad"] = _excentricidad(m.astype(np.uint8))
    f["forma_solidez"] = area / max(cv2.contourArea(casco), 1.0)
    f["forma_aspecto"] = max(rw, rh) / max(min(rw, rh), 1.0)
    f["forma_extension"] = area / max(rw * rh, 1.0)

    # ---------------- Color ----------------
    px = rec[m].astype(np.float64)                      # B, G, R
    for k, canal in enumerate("BGR"):
        f[f"rgb_med{canal}"] = px[:, k].mean()
        f[f"rgb_var{canal}"] = px[:, k].var()

    lab = cv2.cvtColor(rec, cv2.COLOR_BGR2LAB).astype(np.float64)[m]
    L = lab[:, 0] * 100 / 255
    a = lab[:, 1] - 128
    b = lab[:, 2] - 128
    croma = np.hypot(a, b)
    tono = np.degrees(np.arctan2(b, a))                 # -180..180
    f["lab_medL"], f["lab_meda"], f["lab_medb"] = L.mean(), a.mean(), b.mean()
    f["lab_stdL"], f["lab_stda"], f["lab_stdb"] = L.std(), a.std(), b.std()
    f["lab_p10L"], f["lab_p90L"] = np.percentile(L, 10), np.percentile(L, 90)
    f["lab_croma"] = croma.mean()
    f["lab_acromatico"] = float((croma < 8).mean())     # gris / pizarra / blanco
    # Histograma del tono (6 sectores), solo pixeles con color
    con_color = croma >= 8
    hist, _ = np.histogram(tono[con_color], bins=6, range=(-180, 180))
    hist = hist / max(con_color.sum(), 1)
    for k, v in enumerate(hist):
        f[f"lab_tono{k}"] = float(v)

    hsv = cv2.cvtColor(rec, cv2.COLOR_BGR2HSV).astype(np.float64)[m]
    f["hsv_medS"], f["hsv_medV"] = hsv[:, 1].mean(), hsv[:, 2].mean()

    # ---------------- Textura (mejora espacial / filtros) ----------------
    gris = cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY)
    interior = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if interior.sum() < 20:
        interior = m
    gx = cv2.Sobel(gris, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gris, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    lap = cv2.Laplacian(gris, cv2.CV_64F, ksize=3)
    f["tex_sobel_med"] = mag[interior].mean()
    f["tex_sobel_std"] = mag[interior].std()
    f["tex_laplaciano_var"] = lap[interior].var()
    # Grietas: lineas oscuras finas (transformada black-hat)
    k = max(3, int(round(min(gris.shape) * 0.06)) | 1)
    bh = cv2.morphologyEx(gris, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    f["tex_grietas"] = float((bh[interior] > 25).mean())
    f["tex_blackhat_med"] = bh[interior].mean()
    # Matriz de co-ocurrencia (GLCM) dentro del grano; el nivel 0 queda para el fondo
    q = (gris.astype(np.int32) * 31 // 255 + 1).astype(np.uint8)
    q[~interior] = 0
    glcm = graycomatrix(q, distances=[2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=33, symmetric=True, normed=False).astype(np.float64)
    glcm = glcm[1:, 1:]
    glcm /= np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1)
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        f[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())

    f.update(tam)
    return {k: float(v) for k, v in f.items()}


def grupo_de_caracteristica(nombre):
    return nombre.split("_")[0]   # forma, rgb, lab, hsv, tex, glcm
