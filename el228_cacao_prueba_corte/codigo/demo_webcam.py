"""
demo_webcam.py - Evaluacion de un lote de granos de cacao cortados con la camara web

Usa el modelo entrenado por entrenar_cacao.py (resultados/modelo_cacao.joblib).
Sirve para el dataset Cocoa Beans (granos enteros, vista exterior) y para el de
prueba de corte (Mendeley). Con Cocoa Beans se ponen granos enteros, sin cortar.

  python demo_webcam.py                          # camara 0
  python demo_webcam.py --camara 1
  python demo_webcam.py --imagen foto_lote.jpg   # una foto con varios granos

Recomendaciones de captura:
  - Fondo liso y de color distinto al cacao (cartulina blanca o azul), sin sombras fuertes.
  - Luz difusa y constante (el dataset se tomo con LEDs en una caja cerrada).
  - Granos separados entre si. Con el modelo Cocoa Beans: granos enteros (sin cortar).
    Con el modelo de prueba de corte: la cara del corte hacia la camara.

Teclas: [q] salir  [m] ver binaria  [s] guardar captura  [espacio] congelar/continuar
"""

import argparse
import os
import time
from collections import Counter

import cv2
import joblib
import numpy as np

import cacao_lib as cl

ACENTO = (46, 74, 122)          # cacao (BGR)
CLARO = (245, 245, 245)
GRIS = (170, 170, 170)
FUENTE = cv2.FONT_HERSHEY_SIMPLEX

ABREV = {
    "Entero (sano)": "Entero",
    "No fermentado": "No ferm.",
    "Bien fermentado": "Fermentado",
    "Parcialmente fermentado": "Parcial",
    "No fermentado (violeta)": "Violeta",
    "Pizarroso": "Pizarroso",
    "Blanco": "Blanco",
    "Defectuoso": "Defecto",
}


def sin_tildes(t):
    for a, b in zip("áéíóúñÁÉÍÓÚÑ", "aeiounAEIOUN"):
        t = t.replace(a, b)
    return t


def texto(img, t, org, color=CLARO, esc=0.5):
    t = sin_tildes(t)
    cv2.putText(img, t, org, FUENTE, esc, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, t, org, FUENTE, esc, color, 1, cv2.LINE_AA)


def panel(img, lineas, x=None, y=10):
    """Panel semitransparente; por defecto en la esquina superior derecha."""
    h = 22 * len(lineas) + 14
    w = max(cv2.getTextSize(sin_tildes(l), FUENTE, 0.55, 1)[0][0] for l, _ in lineas) + 24
    if x is None:
        x = img.shape[1] - w - 10
    img[y:y + h, x:x + w] = (img[y:y + h, x:x + w] * 0.3).astype(np.uint8)
    for k, (l, c) in enumerate(lineas):
        cv2.putText(img, sin_tildes(l), (x + 12, y + 24 + 22 * k), FUENTE, 0.55, c, 1, cv2.LINE_AA)


def analizar(img, paquete, args):
    granos, bw = cl.segmentar_varios(img, args.area_min, args.umbral)
    res = []
    if granos:
        con_tam = paquete.get("con_tamano", False)
        X = np.array([[cl.caracteristicas(img, m, con_tam)[c] for c in paquete["caracteristicas"]]
                      for m, _ in granos])
        grupos = paquete["modelo_grupo"].predict(X)
        clases = paquete["modelo_clase"].predict(X)
        for (m, bbox), g, c in zip(granos, grupos, clases):
            res.append({"mascara": m, "bbox": bbox, "grupo": str(g), "clase": str(c)})
    return res, bw


def evaluar_lote(res, args):
    n = len(res)
    cnt = Counter(r["grupo"] for r in res)
    pct = {g: 100 * cnt[g] / n for g in cnt} if n else {}
    # Funciona con ambos datasets: Cocoa Beans (Kaggle) y prueba de corte (Mendeley)
    aceptables = pct.get("Bien fermentado", 0) + pct.get("Entero (sano)", 0)
    no_ferm = pct.get("No fermentado", 0) + pct.get("No fermentado (violeta)", 0)
    reglas = [
        ("Sanos/fermentados", aceptables, ">=", args.min_fermentado),
        ("No fermentados", no_ferm, "<=", args.max_violeta),
        ("Pizarrosos", pct.get("Pizarroso", 0), "<=", args.max_pizarroso),
        ("Defectuosos", pct.get("Defectuoso", 0), "<=", args.max_defecto),
    ]
    ok = n >= args.min_granos and all((v >= u) if op == ">=" else (v <= u) for _, v, op, u in reglas)
    return cnt, pct, reglas, ok


def dibujar(img, res, args):
    vista = img.copy()
    for r in res:
        cont, _ = cv2.findContours(r["mascara"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = ACENTO if r["grupo"] == "Bien fermentado" else GRIS
        cv2.drawContours(vista, cont, -1, color, 2 if color == ACENTO else 1, cv2.LINE_AA)
        x, y, w, h = r["bbox"]
        etiqueta = r["clase"] if args.detalle else ABREV.get(r["grupo"], r["grupo"])
        texto(vista, etiqueta, (x, max(14, y - 6)), CLARO, 0.45)

    cnt, pct, reglas, ok = evaluar_lote(res, args)
    lineas = [(f"Granos: {len(res)}", CLARO)]
    for g in cl.GRUPOS_ORDEN:
        if cnt.get(g) and g in ABREV:
            lineas.append((f"  {ABREV[g]:<11} {cnt[g]:>3}  ({pct[g]:.0f} %)", CLARO))
    lineas.append(("", CLARO))
    for nom, v, op, u in reglas:
        cumple = (v >= u) if op == ">=" else (v <= u)
        lineas.append((f"{'v' if cumple else 'x'} {nom} {v:.0f} % ({op} {u:.0f})", CLARO if cumple else GRIS))
    if len(res) < args.min_granos:
        lineas.append((f"Faltan granos (minimo {args.min_granos})", GRIS))
    lineas.append((f"LOTE {'ACEPTADO' if ok else 'RECHAZADO'}", ACENTO if ok else GRIS))
    panel(vista, lineas)
    return vista


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=os.path.join("resultados", "modelo_cacao.joblib"))
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--imagen")
    ap.add_argument("--sin-ventana", action="store_true", help="solo guardar el resultado (modo --imagen)")
    ap.add_argument("--ancho", type=int, default=1280)
    ap.add_argument("--alto", type=int, default=720)
    ap.add_argument("--area-min", type=float, default=0.002, help="area minima de un grano (fraccion de la imagen)")
    ap.add_argument("--umbral", type=int, default=0, help="umbral de segmentacion (0 = Otsu)")
    ap.add_argument("--detalle", action="store_true", help="mostrar las 14 clases en vez de los grupos")
    # Criterios de aceptacion del lote (valores de ejemplo: ajustalos a la norma que uses)
    ap.add_argument("--min-fermentado", type=float, default=70)
    ap.add_argument("--max-violeta", type=float, default=15, help="maximo %% de no fermentados")
    ap.add_argument("--max-pizarroso", type=float, default=5)
    ap.add_argument("--max-defecto", type=float, default=5)
    ap.add_argument("--min-granos", type=int, default=10)
    args = ap.parse_args()

    paquete = joblib.load(args.modelo)

    if args.imagen:
        img = cl.leer_imagen(args.imagen)
        res, _ = analizar(img, paquete, args)
        vista = dibujar(img, res, args)
        salida = os.path.splitext(args.imagen)[0] + "_resultado.png"
        cl.guardar_imagen(salida, vista)
        print(Counter(r["grupo"] for r in res), "->", salida)
        if not args.sin_ventana:
            cv2.imshow("cacao", vista)
            cv2.waitKey(0)
        return

    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camara, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.alto)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la camara (prueba --camara 1)")
    ver_bw, congelado, vista = False, False, None
    print(__doc__.split("Teclas:")[1])
    while True:
        if not congelado:
            ok, img = cap.read()
            if not ok:
                break
            res, bw = analizar(img, paquete, args)
            vista = dibujar(img, res, args)
        cv2.imshow("cacao", vista)
        if ver_bw:
            cv2.imshow("binaria", cv2.resize(bw, None, fx=0.4, fy=0.4))
        t = cv2.waitKey(1) & 0xFF
        if t in (ord("q"), 27):
            break
        elif t == ord(" "):
            congelado = not congelado
        elif t == ord("m"):
            ver_bw = not ver_bw
            if not ver_bw:
                cv2.destroyWindow("binaria")
        elif t == ord("s"):
            n = f"lote_{int(time.time())}.png"
            cl.guardar_imagen(n, vista)
            print("Guardado", n)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
