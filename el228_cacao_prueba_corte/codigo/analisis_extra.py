"""
analisis_extra.py - Analisis adicionales a partir de caracteristicas.csv
(no vuelve a procesar imagenes: usa las 38 medidas ya calculadas).

Uso:
  python analisis_extra.py --csv resultados_corte/caracteristicas.csv --salida resultados_corte/analisis
  python analisis_extra.py --csv resultados/caracteristicas.csv --salida resultados/analisis --objetivo grupo

Genera (en --salida):
  a1_metricas_por_clase.png / .csv   precision, recall y F1 de cada clase (SVM)
  a2_curva_aprendizaje.png            exactitud segun la cantidad de datos de entrenamiento
  a3_mapa_C_gamma.png                 exactitud de la SVM para cada par (C, gamma)
  a4_proyeccion_LDA.png               los granos proyectados en 2 dimensiones (LDA)
  a5_importancia_caracteristicas.png  cuanto cae la exactitud al desordenar cada caracteristica
  a6_seleccion_ANOVA.png              exactitud con las k mejores caracteristicas (prueba F)
  analisis.md                         resumen con todas las cifras

Curso EL228 - Procesamiento Avanzado de Senales e Imagenes (UPC)
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     learning_curve, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import cacao_lib as cl
from entrenar_cacao import ACENTO, REJILLA, TINTA, TINTA2, _plt

META = {"ruta", "clase_original", "clase", "grupo", "estructura", "seg_fraccion", "version"}
# Las 9 caracteristicas de trainClassifierSVM.m (el area solo existe si se entreno con --con-tamano)
CURSO = ["tam_area_px", "forma_excentricidad", "forma_circularidad",
         "rgb_medR", "rgb_medG", "rgb_medB", "rgb_varR", "rgb_varG", "rgb_varB"]
NOMBRES = {
    "forma": "forma", "rgb": "RGB", "lab": "CIELab", "hsv": "HSV", "tex": "textura", "glcm": "GLCM", "tam": "tamano",
}
SEMILLA = 0


def svm(C=10, gamma="scale"):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=gamma,
                                               decision_function_shape="ovo", random_state=SEMILLA))


def etiqueta(col):
    g = col.split("_")[0]
    return f"{col.split('_', 1)[1]} ({NOMBRES.get(g, g)})"


def barras_h(etqs, vals, ruta, titulo, xlabel, errores=None, resaltar=None, xmax=None, fmt="{:.1f}"):
    plt = _plt()
    n = len(etqs)
    fig, ax = plt.subplots(figsize=(6.8, 0.32 * n + 1.1))
    yy = np.arange(n)[::-1]
    colores = [ACENTO if (resaltar is None or resaltar(i)) else "#b9b0aa" for i in range(n)]
    ax.barh(yy, vals, height=0.6, color=colores)
    if errores is not None:
        ax.errorbar(vals, yy, xerr=errores, fmt="none", ecolor=TINTA2, elinewidth=0.8, capsize=2)
    e = np.zeros(n) if errores is None else np.array(errores)
    tope = xmax or max(np.array(vals) + e) * 1.15
    for y_, v, ee in zip(yy, vals, e):
        ax.text(v + ee + tope * 0.01, y_, fmt.format(v), va="center", fontsize=7.5, color=TINTA)
    ax.set_yticks(yy, etqs, fontsize=8)
    ax.set_xlim(0, tope)
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=REJILLA, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(titulo, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(ruta, dpi=170)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="caracteristicas.csv generado por entrenar_cacao.py")
    ap.add_argument("--salida", default="analisis")
    ap.add_argument("--objetivo", default="clase", choices=["clase", "grupo"],
                    help="clasificar las clases originales o los grupos")
    ap.add_argument("--nombre", default="", help="nombre del dataset para los titulos")
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)
    S = lambda n: os.path.join(args.salida, n)

    df = pd.read_csv(args.csv)
    cols = [c for c in df.columns if c not in META]
    X, y = df[cols].values, df[args.objetivo].astype(str).values
    clases = sorted(set(y))
    nc = len(clases)
    pre = f"{args.nombre} - " if args.nombre else ""
    print(f"{len(df)} muestras, {len(cols)} caracteristicas, {nc} clases ({args.objetivo})")
    R = {}

    Xe, Xv, ye, yv = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEMILLA)
    cv = StratifiedKFold(5, shuffle=True, random_state=1)

    # ---------- a3. Mapa C x gamma (se hace primero: da los mejores parametros) ----------
    Cs = [0.1, 1, 10, 100, 1000, 10000]
    gammas = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
    gs = GridSearchCV(svm(), {"svc__C": Cs, "svc__gamma": gammas}, cv=cv, n_jobs=-1)
    gs.fit(Xe, ye)
    M = gs.cv_results_["mean_test_score"].reshape(len(Cs), len(gammas)) * 100
    bC, bg = gs.best_params_["svc__C"], gs.best_params_["svc__gamma"]
    R["mejor_C"], R["mejor_gamma"], R["mejor_cv"] = bC, bg, gs.best_score_ * 100
    print(f"Mejores parametros: C={bC}, gamma={bg}  (CV {gs.best_score_ * 100:.1f} %)")
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff", ACENTO]), aspect="auto",
              vmin=M.min(), vmax=M.max())
    for i in range(len(Cs)):
        for j in range(len(gammas)):
            fuerte = M[i, j] > M.min() + 0.6 * (M.max() - M.min())
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if fuerte else TINTA, fontweight="bold" if (Cs[i] == bC and gammas[j] == bg) else "normal")
    ax.set_xticks(range(len(gammas)), [str(g) for g in gammas])
    ax.set_yticks(range(len(Cs)), [str(c) for c in Cs])
    ax.set_xlabel("gamma (ancho del kernel RBF)")
    ax.set_ylabel("C (penalizacion)")
    ax.set_title(f"{pre}SVM: mejor C = {bC}, gamma = {bg} ({gs.best_score_ * 100:.1f} %)")
    ax.spines[:].set_visible(True)
    fig.text(0.01, 0.01, "Exactitud media (%) en validacion cruzada de 5 particiones sobre el 70 %.", fontsize=7, color=TINTA2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(S("a3_mapa_C_gamma.png"), dpi=170)
    plt.close(fig)

    modelo = svm(bC, bg).fit(Xe, ye)
    yp = modelo.predict(Xv)
    R["test_acc"] = accuracy_score(yv, yp) * 100

    # ---------- a1. Metricas por clase ----------
    p, r, f, s = precision_recall_fscore_support(yv, yp, labels=clases, zero_division=0)
    met = pd.DataFrame({"clase": clases, "precision": p * 100, "recall": r * 100, "f1": f * 100, "n_validacion": s})
    met = met.sort_values("f1", ascending=False)
    met.round(1).to_csv(S("a1_metricas_por_clase.csv"), index=False)
    corte = np.median(met["f1"])
    barras_h(list(met["clase"]), list(met["f1"]), S("a1_metricas_por_clase.png"),
             f"{pre}F1 por clase: {met['f1'].min():.0f} a {met['f1'].max():.0f} % (marron: mitad mas dificil)",
             "F1 en el 30 % de validacion (%)", resaltar=lambda i: list(met["f1"])[i] < corte, xmax=110)
    R["metricas"] = met

    # ---------- a2. Curva de aprendizaje ----------
    fr = np.linspace(0.1, 1.0, 8)
    tam, tr, va = learning_curve(svm(bC, bg), Xe, ye, train_sizes=fr, cv=cv, n_jobs=-1, shuffle=True,
                                 random_state=SEMILLA)
    trm, vam, vas = tr.mean(1) * 100, va.mean(1) * 100, va.std(1) * 100
    R["curva"] = list(zip(tam, vam))
    pend = (vam[-1] - vam[-3]) / max(tam[-1] - tam[-3], 1) * 100   # puntos por cada 100 granos mas
    R["pendiente_final"] = pend
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(tam, trm, color="#9a9a9a", lw=1.2, marker="o", ms=3.5, label="entrenamiento")
    ax.fill_between(tam, vam - vas, vam + vas, color=ACENTO, alpha=0.12, lw=0)
    ax.plot(tam, vam, color=ACENTO, lw=2, marker="o", ms=4, label="validacion cruzada")
    ax.annotate(f"{vam[-1]:.1f} %", (tam[-1], vam[-1]), textcoords="offset points", xytext=(6, -12),
                fontsize=8, color=TINTA)
    ax.set_xlabel("Granos usados para entrenar")
    ax.set_ylabel("Exactitud (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, color=REJILLA, lw=0.5)
    ax.set_axisbelow(True)
    tend = "sigue subiendo (mas imagenes ayudarian)" if pend > 1 else "se aplana (mas imagenes ayudarian poco)"
    ax.set_title(f"{pre}La exactitud {tend}", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(S("a2_curva_aprendizaje.png"), dpi=170)
    plt.close(fig)

    # ---------- a4. Proyeccion LDA ----------
    Z = LinearDiscriminantAnalysis(n_components=2).fit(StandardScaler().fit_transform(X), y)
    P = Z.transform(StandardScaler().fit_transform(X))
    var = Z.explained_variance_ratio_[:2] * 100
    grupos = df["grupo"].astype(str).values
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    orden = [g for g in cl.GRUPOS_ORDEN if g in set(grupos)] + sorted(set(grupos) - set(cl.GRUPOS_ORDEN))
    marc = ["o", "s", "^", "D", "v", "P", "X", "<"]
    grises = ["#c4c4c4", "#a0a0a0", "#7c7c7c", "#585858", "#343434", "#b0b0b0", "#606060"]
    k = 0
    for g in orden:
        m = grupos == g
        if g == "Bien fermentado":
            ax.scatter(P[m, 0], P[m, 1], s=11, color=ACENTO, label=g, zorder=3)
        else:
            ax.scatter(P[m, 0], P[m, 1], s=11, marker=marc[k % 8], facecolors="none",
                       edgecolors=grises[k % 7], linewidths=0.7, label=g)
            k += 1
    ax.set_xlabel(f"Discriminante 1 ({var[0]:.0f} % de la separacion)")
    ax.set_ylabel(f"Discriminante 2 ({var[1]:.0f} %)")
    ax.grid(True, color=REJILLA, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    ax.set_title(f"{pre}Proyeccion LDA de las 38 caracteristicas: cada punto es un grano", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(S("a4_proyeccion_LDA.png"), dpi=170)
    plt.close(fig)
    R["lda_var"] = var

    # ---------- a5. Importancia por permutacion ----------
    imp = permutation_importance(modelo, Xv, yv, n_repeats=15, random_state=SEMILLA, n_jobs=-1)
    orden_i = np.argsort(imp.importances_mean)[::-1][:15]
    R["importancia"] = [(cols[i], imp.importances_mean[i] * 100) for i in orden_i]
    top = [cols[i] for i in orden_i]
    color_de = lambda i: top[i].startswith(("lab_", "hsv_", "rgb_"))
    barras_h([etiqueta(c) for c in top], list(imp.importances_mean[orden_i] * 100),
             S("a5_importancia_caracteristicas.png"),
             f"{pre}Las 15 caracteristicas mas importantes (color en marron)",
             "Caida de exactitud al desordenarla (puntos %)",
             errores=list(imp.importances_std[orden_i] * 100), resaltar=color_de, fmt="{:.1f}")

    # ---------- a6. Seleccion por ANOVA (prueba F) ----------
    F, _ = f_classif(StandardScaler().fit_transform(Xe), ye)
    F = np.nan_to_num(F, nan=0.0)   # caracteristicas constantes (p. ej. un sector de tono vacio)
    rank = np.argsort(F)[::-1]
    ks = [k for k in (1, 2, 3, 5, 8, 10, 15, 20, 25, 30, len(cols)) if k <= len(cols)]
    acc_k = []
    for k_ in ks:
        sel = rank[:k_]
        s_ = cross_val_score(svm(bC, bg), Xe[:, sel], ye, cv=cv, n_jobs=-1)
        acc_k.append((k_, s_.mean() * 100, s_.std() * 100))
    R["anova"] = acc_k
    R["anova_top"] = [cols[i] for i in rank[:8]]
    mejor_total = max(a for _, a, _ in acc_k)
    k95 = next(k_ for k_, a, _ in acc_k if a >= mejor_total - 1)
    R["anova_max"] = mejor_total
    R["k_casi_igual"] = k95
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    kk = [a[0] for a in acc_k]
    mm = np.array([a[1] for a in acc_k])
    ss = np.array([a[2] for a in acc_k])
    ax.fill_between(kk, mm - ss, mm + ss, color=ACENTO, alpha=0.12, lw=0)
    ax.plot(kk, mm, color=ACENTO, lw=2, marker="o", ms=4)
    ax.axvline(k95, color=TINTA2, lw=0.8, ls="--")
    ax.text(k95 - 0.6, mm.min() + 2, f"k = {k95}", fontsize=8, color=TINTA, ha="right")
    ax.set_xlabel("Numero de caracteristicas (ordenadas por la prueba F de ANOVA)")
    ax.set_ylabel("Exactitud CV (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, color=REJILLA, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(f"{pre}Con {k95} de las {len(cols)} caracteristicas se llega a 1 punto del maximo ({mejor_total:.1f} %)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(S("a6_seleccion_ANOVA.png"), dpi=170)
    plt.close(fig)

    # ---------- Replica de las caracteristicas del curso ----------
    curso = [c for c in CURSO if c in cols]
    s_curso = cross_val_score(svm(bC, bg), Xe[:, [cols.index(c) for c in curso]], ye, cv=cv, n_jobs=-1)
    R["curso"] = (len(curso), s_curso.mean() * 100, s_curso.std() * 100, "tam_area_px" in cols)

    escribir(R, args, cols, nc, S("analisis.md"))
    print(f"Listo. Resultados en {os.path.abspath(args.salida)}")


def escribir(R, args, cols, nc, ruta):
    met = R["metricas"]
    n_c, a_c, s_c, con_area = R["curso"]
    L = [f"# Analisis adicional - {args.nombre or args.csv}", "",
         f"Objetivo: `{args.objetivo}` ({nc} clases), {len(cols)} caracteristicas. "
         "Todas las cifras de validacion cruzada (CV) usan 5 particiones sobre el 70 % de entrenamiento.", "",
         "## Hiperparametros (a3)",
         f"- Mejor SVM: C = {R['mejor_C']}, gamma = {R['mejor_gamma']}, CV = {R['mejor_cv']:.1f} %, "
         f"exactitud en el 30 % de validacion = {R['test_acc']:.1f} %.", "",
         "## Metricas por clase (a1)", "", met.round(1).to_markdown(index=False), "",
         "## Curva de aprendizaje (a2)", "",
         "| Granos de entrenamiento | Exactitud CV (%) |", "|---|---|"]
    L += [f"| {int(t)} | {v:.1f} |" for t, v in R["curva"]]
    L += ["", f"Pendiente final: {R['pendiente_final']:.1f} puntos por cada 100 granos adicionales.", "",
          "## Proyeccion LDA (a4)",
          f"- Los 2 primeros discriminantes explican {R['lda_var'][0]:.0f} % y {R['lda_var'][1]:.0f} % de la separacion entre clases.", "",
          "## Importancia por permutacion (a5)", "", "| Caracteristica | Caida de exactitud (puntos %) |", "|---|---|"]
    L += [f"| {c} | {v:.1f} |" for c, v in R["importancia"]]
    L += ["", "## Seleccion por ANOVA (a6)", "", "| k caracteristicas | Exactitud CV (%) |", "|---|---|"]
    L += [f"| {k} | {a:.1f} ± {s:.1f} |" for k, a, s in R["anova"]]
    L += ["", f"Las 8 con mayor F: {', '.join(R['anova_top'])}.",
          f"Maximo: {R['anova_max']:.1f} %. Con {R['k_casi_igual']} caracteristicas se queda a 1 punto o menos de ese maximo.", "",
          "## Conjunto basico de 8 caracteristicas (excentricidad, circularidad, medias y varianzas RGB)",
          f"- Con las {n_c} caracteristicas basicas{'' if con_area else ' (sin el area, que este modelo no guarda)'}: "
          f"CV = {a_c:.1f} % ± {s_c:.1f}, frente a {R['mejor_cv']:.1f} % con las {len(cols)}."]
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
