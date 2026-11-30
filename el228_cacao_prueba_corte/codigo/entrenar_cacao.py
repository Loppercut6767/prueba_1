"""
entrenar_cacao.py - Clasificacion de granos de cacao por prueba de corte
Dataset: Santos, Palmeira & Jesus (2019), "An image dataset of cut-test-classified
cocoa beans", Data in Brief 24:103916. Copia en Mendeley Data: doi 10.17632/pcx7mj68yn

Uso:
  python entrenar_cacao.py --datos ruta/al/dataset            (carpeta o .zip)
  python entrenar_cacao.py --datos ruta --subset nombre       (si el zip trae varios sub-datasets)

Salida (carpeta resultados/):
  caracteristicas.csv, modelo_cacao.joblib, resultados.md y figuras PNG
"""

import argparse
import os
import sys
import time
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

import cacao_lib as cl

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# Estilo sobrio: linea fina, grises y un solo acento
ACENTO = "#7a4a2e"
TINTA = "#222222"
TINTA2 = "#666666"
REJILLA = "#dddddd"


# --------------------------------------------------------------------------
# 1. Lectura del dataset
# --------------------------------------------------------------------------
ARCHIVOS_COMPRIMIDOS = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def _descomprimir(archivo, destino):
    import shutil
    print("Descomprimiendo", os.path.basename(archivo))
    try:
        if zipfile.is_zipfile(archivo):
            with zipfile.ZipFile(archivo) as z:
                z.extractall(destino)
        else:
            shutil.unpack_archive(archivo, destino)
    except Exception as e:
        print(f"  No se pudo descomprimir ({e})")


def preparar_carpeta(ruta):
    """Descomprime el dataset (y los comprimidos que traiga dentro, en varios niveles)."""
    if os.path.isfile(ruta):
        destino = os.path.splitext(ruta)[0] + "_extraido"
        if not os.path.isdir(destino):
            _descomprimir(ruta, destino)
        ruta = destino
    for _ in range(3):   # zips dentro de zips dentro de zips
        nuevos = 0
        for raiz, _, archivos in os.walk(ruta):
            for a in archivos:
                p = os.path.join(raiz, a)
                al = a.lower()
                ext = next((e for e in ARCHIVOS_COMPRIMIDOS if al.endswith(e)), None)
                if ext and not os.path.isdir(p[:-len(ext)]):
                    _descomprimir(p, p[:-len(ext)])
                    nuevos += 1
                elif al.endswith((".rar", ".7z")):
                    print(f"  Aviso: {a} es {al.rsplit('.', 1)[-1].upper()}; descomprimelo a mano "
                          f"(7-Zip) en esta misma carpeta y vuelve a ejecutar.")
        if not nuevos:
            break
    return ruta


def inventario(raiz):
    """Si no hay imagenes, muestra que tipos de archivo hay para saber como leerlos."""
    from collections import Counter
    c, ejemplos = Counter(), []
    for r, _, archivos in os.walk(raiz):
        for a in archivos:
            ext = os.path.splitext(a)[1].lower() or "(sin extension)"
            c[ext] += 1
            if len(ejemplos) < 15:
                ejemplos.append(os.path.relpath(os.path.join(r, a), raiz))
    print("\nTipos de archivo encontrados:")
    for ext, n in c.most_common(15):
        print(f"  {ext:16s} {n}")
    print("Ejemplos:")
    for e in ejemplos:
        print("  ", e)


def listar_imagenes(raiz, subset=None):
    """Clase = carpeta que contiene la imagen. Si hay varios sub-datasets
    (la misma clase en carpetas distintas) se usa solo uno para no mezclar
    versiones del mismo grano (fuga de datos)."""
    por_padre = defaultdict(list)
    for r, _, archivos in os.walk(raiz):
        for a in archivos:
            if a.lower().endswith(EXT) and not a.startswith("._"):
                por_padre[r].append(os.path.join(r, a))
    if not por_padre:
        inventario(raiz)
        sys.exit(f"\nNo se encontraron imagenes en {raiz}. Copia estas lineas y envialas.")

    # Agrupa carpetas de clase por su carpeta abuela (= sub-dataset)
    subdatasets = defaultdict(dict)
    for padre, imgs in por_padre.items():
        subdatasets[os.path.dirname(padre)][os.path.basename(padre)] = imgs
    candidatos = {k: v for k, v in subdatasets.items() if len(v) >= 2}
    if not candidatos:
        sys.exit("No se reconocio una estructura de carpetas por clase.")

    if len(candidatos) > 1:
        print("\nSe encontraron varios sub-datasets:")
        for k, v in candidatos.items():
            print(f"  - {os.path.relpath(k, raiz)}  ({len(v)} clases, {sum(map(len, v.values()))} imagenes)")
        if subset:
            elegidos = [k for k in candidatos if subset.lower() in k.lower()]
            if not elegidos:
                sys.exit(f"Ningun sub-dataset contiene '{subset}'")
            clave = elegidos[0]
        else:
            clave = max(candidatos, key=lambda k: sum(map(len, candidatos[k].values())))
            print("Usando el mas grande. Cambialo con --subset <texto>.")
    else:
        clave = next(iter(candidatos))

    filas = []
    for clase, imgs in sorted(candidatos[clave].items()):
        nombre_es, grupo, estructura = cl.interpretar_clase(clase)
        for p in sorted(imgs):
            filas.append({"ruta": p, "clase_original": clase, "clase": nombre_es,
                          "grupo": grupo, "estructura": estructura or ""})
    print(f"\nSub-dataset: {os.path.relpath(clave, raiz)}  ->  {len(filas)} imagenes, "
          f"{len(candidatos[clave])} clases")
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# 2. Extraccion de caracteristicas (en paralelo)
# --------------------------------------------------------------------------
def procesar_imagen(ruta, max_lado, con_tamano=False):
    img = cl.leer_imagen(ruta)
    if img is None:
        return None
    img = cl.reducir(img, max_lado)
    mascara = cl.segmentar_un_grano(img)
    if mascara is None:
        return None
    f = cl.caracteristicas(img, mascara, con_tamano)
    f["seg_fraccion"] = float((mascara > 0).mean())   # control de calidad
    return f


def extraer_todo(df, max_lado, cache, n_jobs, con_tamano=False):
    if os.path.exists(cache):
        previo = pd.read_csv(cache)
        if (set(previo["ruta"]) == set(df["ruta"]) and "version" in previo
                and str(previo["version"].iloc[0]) == cl.VERSION + ("+tam" if con_tamano else "")):
            print("Usando caracteristicas en cache:", cache)
            return previo
    from joblib import Parallel, delayed
    t0 = time.time()
    print(f"Extrayendo caracteristicas de {len(df)} imagenes...")
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(procesar_imagen)(r, max_lado, con_tamano) for r in df["ruta"])
    ok = [i for i, r in enumerate(res) if r is not None]
    if len(ok) < len(df):
        print(f"  Aviso: {len(df) - len(ok)} imagenes no se pudieron leer o segmentar")
    if not ok:
        ej = df["ruta"].iloc[0]
        img = cl.leer_imagen(ej)
        sys.exit(f"Ninguna imagen se pudo procesar. Ejemplo: {ej}\n"
                 f"  lectura: {'OK ' + str(img.shape) if img is not None else 'FALLA'}\n"
                 "Copia estas lineas y envialas.")
    feats = pd.DataFrame([res[i] for i in ok])
    out = pd.concat([df.iloc[ok].reset_index(drop=True), feats], axis=1)
    out["version"] = cl.VERSION + ("+tam" if con_tamano else "")
    out.to_csv(cache, index=False)
    print(f"  listo en {time.time() - t0:.0f} s")
    return out


# --------------------------------------------------------------------------
# 3. Modelos
# --------------------------------------------------------------------------
def modelos():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    svm = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(kernel="rbf", decision_function_shape="ovo",
                                            random_state=0)),
        {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01, 0.05]},
        cv=cv, n_jobs=-1)
    return {
        "SVM (RBF)": svm,
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Random Forest": RandomForestClassifier(400, random_state=0, n_jobs=-1),
    }


def experimento(X, y, nombre, columnas):
    """70/30 estratificado + validacion cruzada 5-fold sobre el 70 %."""
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

    Xe, Xv, ye, yv, ie, iv = train_test_split(X, y, np.arange(len(y)), test_size=0.30,
                                              stratify=y, random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=1)
    tabla, mejor = [], None
    for nom, mod in modelos().items():
        cvs = cross_val_score(clone(mod), Xe, ye, cv=cv, n_jobs=-1)
        mod.fit(Xe, ye)
        yp = mod.predict(Xv)
        fila = {"modelo": nom, "cv_media": cvs.mean(), "cv_std": cvs.std(),
                "test_acc": accuracy_score(yv, yp),
                "test_f1": f1_score(yv, yp, average="macro")}
        if hasattr(mod, "best_params_"):
            fila["params"] = str(mod.best_params_)
        tabla.append(fila)
        if nom.startswith("SVM"):
            mejor = (mod, yp)
        print(f"  [{nombre}] {nom:14s} CV={cvs.mean():.3f}±{cvs.std():.3f}  "
              f"test acc={fila['test_acc']:.3f}  F1={fila['test_f1']:.3f}")
    return pd.DataFrame(tabla), mejor, (yv, iv)


# --------------------------------------------------------------------------
# 4. Figuras
# --------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
        "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
        "axes.titleweight": "normal", "axes.titlesize": 10.5, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


def fig_confusion(yv, yp, clases, ruta, titulo):
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import confusion_matrix
    plt = _plt()
    cm = confusion_matrix(yv, yp, labels=clases)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(clases)
    lado = 2.2 + 0.52 * n
    fig, ax = plt.subplots(figsize=(lado + 1.2, lado))
    cmap = LinearSegmentedColormap.from_list("s", ["#ffffff", ACENTO])
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if cmn[i, j] > 0.55 else TINTA)
    ax.set_xticks(range(n), clases, rotation=50, ha="right")
    ax.set_yticks(range(n), clases)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(titulo)
    ax.set_xticks(np.arange(-.5, n), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color=REJILLA, linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(True)
    fig.text(0.01, 0.005, "Valores en % de cada fila (clase real). Conjunto de validacion (30 %).",
             fontsize=7, color=TINTA2)
    fig.tight_layout()
    fig.savefig(ruta, dpi=170)
    plt.close(fig)


def fig_barras(etiquetas, valores, errores, ruta, titulo, xlabel="Exactitud en validacion (%)"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(etiquetas) + 1.0))
    yy = np.arange(len(etiquetas))[::-1]
    ax.barh(yy, np.array(valores) * 100, height=0.55, color=ACENTO)
    if errores is not None:
        ax.errorbar(np.array(valores) * 100, yy, xerr=np.array(errores) * 100, fmt="none",
                    ecolor=TINTA2, elinewidth=0.8, capsize=2)
    errs = np.zeros(len(valores)) if errores is None else np.array(errores)
    for y_, v, e in zip(yy, valores, errs):
        ax.text((v + e) * 100 + 1.5, y_, f"{v * 100:.1f}", va="center", fontsize=8, color=TINTA)
    ax.set_yticks(yy, etiquetas)
    ax.set_xlim(0, 112)
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=REJILLA, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=170)
    plt.close(fig)


def fig_mosaico(df, ruta, max_lado, titulo, filas_df=None, etiqueta=None):
    """Un ejemplo por clase con el contorno segmentado (control de la segmentacion)."""
    plt = _plt()
    if filas_df is None:
        filas_df = df.groupby("clase", sort=False).head(1)
    n = len(filas_df)
    cols = min(7, n)
    filas = int(np.ceil(n / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(cols * 1.7, filas * 1.95))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for ax, (_, r) in zip(axs, filas_df.iterrows()):
        img = cl.reducir(cl.leer_imagen(r["ruta"]), max_lado)
        m = cl.segmentar_un_grano(img)
        vis = img.copy()
        if m is not None:
            c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, c, -1, (255, 255, 255), max(1, max_lado // 300), cv2.LINE_AA)
            x, y, w, h = cv2.boundingRect(max(c, key=cv2.contourArea))
            p = int(0.08 * max(w, h))
            vis = vis[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(etiqueta(r) if etiqueta else r["clase"], fontsize=7, loc="center", color=TINTA)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def fig_dispersion(df, ruta):
    """Dos caracteristicas de color interpretables: a* (rojo-verde) vs L* (luminosidad)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    grises = ["#bbbbbb", "#999999", "#777777", "#555555", "#333333"]
    otros = [g for g in cl.GRUPOS_ORDEN if g in set(df["grupo"]) and g != "Bien fermentado"]
    marcadores = ["o", "s", "^", "D", "v", "P"]
    for k, g in enumerate(otros):
        d = df[df["grupo"] == g]
        ax.scatter(d["lab_meda"], d["lab_medL"], s=10, marker=marcadores[k % 6],
                   facecolors="none", edgecolors=grises[k % 5], linewidths=0.7, label=g)
    d = df[df["grupo"] == "Bien fermentado"]
    ax.scatter(d["lab_meda"], d["lab_medL"], s=12, color=ACENTO, label="Bien fermentado", zorder=3)
    ax.set_xlabel("a* medio (verde  -  rojo/violeta)")
    ax.set_ylabel("L* medio (luminosidad)")
    ax.grid(True, color=REJILLA, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    ax.set_title("Espacio de color CIELab: cada punto es un grano")
    fig.tight_layout()
    fig.savefig(ruta, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Programa principal
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True, help="carpeta o .zip del dataset")
    ap.add_argument("--subset", help="texto para elegir un sub-dataset")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--max-lado", type=int, default=640, help="lado mayor tras el submuestreo")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--nombre", default="Clasificacion de granos de cacao", help="titulo del informe")
    ap.add_argument("--con-tamano", action="store_true",
                    help="agrega area/largo/ancho en pixeles (solo si todas las fotos tienen la misma escala)")
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    S = lambda n: os.path.join(args.salida, n)

    df = listar_imagenes(preparar_carpeta(args.datos), args.subset)
    df = extraer_todo(df, args.max_lado, S("caracteristicas.csv"), args.jobs, args.con_tamano)
    meta = ["ruta", "clase_original", "clase", "grupo", "estructura", "seg_fraccion", "version"]
    cols = [c for c in df.columns if c not in meta]
    X = df[cols].values

    print("\nMuestras por clase:")
    print(df["clase"].value_counts().to_string())
    fig_mosaico(df, S("fig1_segmentacion_por_clase.png"), args.max_lado,
                "Segmentacion: un ejemplo por clase (contorno en blanco)")
    fig_dispersion(df, S("fig2_color_Lab.png"))

    informe = {}
    # --- A. Clases originales
    ncl = df["clase"].nunique()
    print(f"\nA) {ncl} clases originales")
    tA, (svmA, ypA), (yvA, ivA) = experimento(X, df["clase"].values, f"{ncl} clases", cols)
    grupo_de = df.groupby("clase")["grupo"].first().to_dict()
    orden_cl = sorted(grupo_de, key=lambda c: (
        cl.GRUPOS_ORDEN.index(grupo_de[c]) if grupo_de[c] in cl.GRUPOS_ORDEN else 99, c))
    fig_confusion(yvA, ypA, orden_cl, S("fig3_confusion_clases.png"),
                  f"SVM RBF - {ncl} clases (exactitud {tA.iloc[0]['test_acc'] * 100:.1f} %)")
    informe["A"] = tA

    # --- B. Grupos (solo si agrupan varias clases)
    svmB = None
    if 2 <= df["grupo"].nunique() < df["clase"].nunique():
        ng = df["grupo"].nunique()
        print(f"\nB) Grupos de calidad ({ng} grupos)")
        tB, (svmB, ypB), (yvB, _) = experimento(X, df["grupo"].values, "grupos", cols)
        gr = [g for g in cl.GRUPOS_ORDEN if g in set(df["grupo"])] + \
             sorted(g for g in set(df["grupo"]) if g not in cl.GRUPOS_ORDEN)
        fig_confusion(yvB, ypB, gr, S("fig4_confusion_grupos.png"),
                      f"SVM RBF - {ng} grupos de calidad (exactitud {tB.iloc[0]['test_acc'] * 100:.1f} %)")
        informe["B"] = tB

    # --- C. Estructura interna: compartimentado vs en placa
    d_est = df[df["estructura"].isin(["Compartimentado", "En placa"])]
    if d_est["estructura"].nunique() == 2:
        print("\nC) Estructura interna (compartimentado vs en placa)")
        tC, (_, ypC), (yvC, _) = experimento(d_est[cols].values, d_est["estructura"].values,
                                             "estructura", cols)
        fig_confusion(yvC, ypC, ["Compartimentado", "En placa"], S("fig5_confusion_estructura.png"),
                      f"SVM RBF - estructura interna (exactitud {tC.iloc[0]['test_acc'] * 100:.1f} %)")
        informe["C"] = tC

    # --- D. Que aporta cada grupo de caracteristicas (SVM, clases originales)
    print(f"\nD) Aporte de cada grupo de caracteristicas (SVM, {ncl} clases)")
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    grupos_f = {
        "Solo forma": [c for c in cols if c.startswith("forma_")],
        "Solo tamano (px)": [c for c in cols if c.startswith("tam_")],
        "Solo color RGB (curso)": [c for c in cols if c.startswith("rgb_")],
        "Solo color Lab + HSV": [c for c in cols if c.startswith(("lab_", "hsv_"))],
        "Solo textura": [c for c in cols if c.startswith(("tex_", "glcm_"))],
        "Color + textura": [c for c in cols if c.startswith(("rgb_", "lab_", "hsv_", "tex_", "glcm_"))],
        "Todas": cols,
    }
    abl = []
    cv = StratifiedKFold(5, shuffle=True, random_state=2)
    grupos_f = {k: v for k, v in grupos_f.items() if v}
    for nom, cc in grupos_f.items():
        s = cross_val_score(modelos()["SVM (RBF)"], df[cc].values, df["clase"].values, cv=cv, n_jobs=-1)
        abl.append({"conjunto": nom, "n_caract": len(cc), "cv_media": s.mean(), "cv_std": s.std()})
        print(f"  {nom:24s} ({len(cc):2d})  {s.mean():.3f} ± {s.std():.3f}")
    abl = pd.DataFrame(abl)
    fig_barras(abl["conjunto"], abl["cv_media"], abl["cv_std"], S("fig6_aporte_caracteristicas.png"),
               f"SVM {df['clase'].nunique()} clases: exactitud segun el grupo de caracteristicas",
               "Exactitud, validacion cruzada 5-fold (%)")
    informe["D"] = abl

    # --- Comparacion de modelos
    nc = df["clase"].nunique()
    etq = [f"{m} - {nc} clases" for m in tA["modelo"]]
    val = list(tA["test_acc"])
    if "B" in informe:
        etq += [f"{m} - grupos" for m in informe["B"]["modelo"]]
        val += list(informe["B"]["test_acc"])
    fig_barras(etq, val, None, S("fig7_modelos.png"), "Comparacion de clasificadores (validacion 30 %)")

    # --- Errores de la SVM (clases originales)
    err = [(i, p) for i, (t, p) in enumerate(zip(yvA, ypA)) if t != p]
    if err:
        fe = df.iloc[[ivA[i] for i, _ in err[:14]]].copy()
        fe["pred"] = [p for _, p in err[:14]]
        fig_mosaico(df, S("fig8_errores.png"), args.max_lado, "Ejemplos mal clasificados (real -> predicho)",
                    filas_df=fe, etiqueta=lambda r: f"{r['clase']}\n-> {r['pred']}")

    # --- Modelo final (todos los datos) para la webcam
    import joblib
    svmA.fit(X, df["clase"].values)
    if svmB is not None:
        svmB.fit(X, df["grupo"].values)
    joblib.dump({"caracteristicas": cols, "modelo_clase": svmA.best_estimator_,
                 "modelo_grupo": svmB.best_estimator_ if svmB is not None else svmA.best_estimator_,
                 "max_lado": args.max_lado, "con_tamano": args.con_tamano},
                S("modelo_cacao.joblib"))

    escribir_informe(df, informe, S("resultados.md"), args.nombre)
    print("\nResultados en", os.path.abspath(args.salida))


def escribir_informe(df, inf, ruta, nombre):
    def tabla(t):
        t = t.copy()
        for c in ("cv_media", "test_acc", "test_f1"):
            if c in t:
                t[c] = (t[c] * 100).map("{:.1f}".format)
        if "cv_std" in t:
            t["cv_std"] = (t["cv_std"] * 100).map("{:.1f}".format)
        return t.fillna("-").to_markdown(index=False)

    L = [f"# Resultados - {nombre}", "",
         f"Imagenes procesadas: {len(df)}  |  clases: {df['clase'].nunique()}  |  "
         f"caracteristicas: {len([c for c in df.columns if '_' in c and c.split('_')[0] in ('forma','rgb','lab','hsv','tex','glcm','tam')])}",
         "", "cv_media / cv_std: validacion cruzada 5-fold sobre el 70 % (en %). "
         "test_acc / test_f1: exactitud y F1-macro sobre el 30 % reservado (en %).", ""]
    nc, ng = df["clase"].nunique(), df["grupo"].nunique()
    titulos = {"A": f"A. {nc} clases originales", "B": f"B. Grupos de calidad ({ng} grupos)",
               "C": "C. Estructura interna (compartimentado vs en placa)",
               "D": f"D. Aporte de cada grupo de caracteristicas (SVM, {nc} clases)"}
    for k, t in inf.items():
        L += [f"## {titulos[k]}", "", tabla(t), ""]
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
