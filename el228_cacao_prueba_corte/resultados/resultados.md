# Resultados - Calidad de granos de cacao (dataset Cocoa Beans, 6 clases)

Imagenes procesadas: 614  |  clases: 6  |  caracteristicas: 38

cv_media / cv_std: validacion cruzada 5-fold sobre el 70 % (en %). test_acc / test_f1: exactitud y F1-macro sobre el 30 % reservado (en %).

## A. 6 clases originales

| modelo        |   cv_media |   cv_std |   test_acc |   test_f1 | params                             |
|:--------------|-----------:|---------:|-----------:|----------:|:-----------------------------------|
| SVM (RBF)     |       75.1 |      5.3 |       75.1 |      75.1 | {'svc__C': 10, 'svc__gamma': 0.01} |
| k-NN (k=5)    |       61.5 |      4.7 |       69.2 |      69.4 | -                                  |
| Random Forest |       76   |      4.3 |       73.5 |      73.4 | -                                  |

## B. Grupos de calidad (4 grupos)

| modelo        |   cv_media |   cv_std |   test_acc |   test_f1 | params                             |
|:--------------|-----------:|---------:|-----------:|----------:|:-----------------------------------|
| SVM (RBF)     |       79.3 |      3.4 |       82.2 |      75.1 | {'svc__C': 10, 'svc__gamma': 0.01} |
| k-NN (k=5)    |       75.1 |      3.5 |       75.1 |      65.5 | -                                  |
| Random Forest |       81.4 |      5.4 |       82.2 |      75.6 | -                                  |

## D. Aporte de cada grupo de caracteristicas (SVM, 6 clases)

| conjunto               |   n_caract |   cv_media |   cv_std |
|:-----------------------|-----------:|-----------:|---------:|
| Solo forma             |          5 |       45.4 |      3.6 |
| Solo color RGB (curso) |          6 |       61.1 |      3.6 |
| Solo color Lab + HSV   |         18 |       68.7 |      2.4 |
| Solo textura           |          9 |       54.4 |      5.4 |
| Color + textura        |         33 |       73.3 |      4   |
| Todas                  |         38 |       73.8 |      3.3 |

## Interpretación

**Dataset.** Se usó *Cocoa Beans* (Kaggle), que ya está en `../data/raw/Cocoa Beans/`. Tiene 614 imágenes de granos enteros vistos por fuera, un grano por imagen y 6 clases balanceadas. Se usó porque el dataset de prueba de corte (Mendeley) no se pudo descargar.

**Exactitud por clase.** Corresponde al recall de la SVM sobre el 30 % de validación (`fig3`):

| Clase | Recall | Comentario |
|---|---|---|
| Fracción | 93 % | La forma irregular y el tamaño pequeño la separan bien. |
| Mohoso | 84 % | Se distingue por el color (más oscuro y gris) y la textura. |
| Partido | 80 % | A veces se confunde con mohoso. |
| No fermentado | 73 % | Se confunde con entero. |
| Fermentado | 69 % | Se confunde con entero. |
| Entero | 52 % | Es la clase más difícil. |

**Por qué falla "Entero".** "Entero" describe la integridad física del grano, no su fermentación. Un grano entero también está fermentado o no fermentado, así que sus colores se solapan con esas dos clases (`fig2`).

**Agrupando en 4 categorías** (entero, bien fermentado, no fermentado, defectuoso), la exactitud sube a 82.2 %. Los defectuosos (mohoso, partido y fracción) se reconocen en un 97 % (`fig4`).

**Aporte de cada grupo de características** (`fig6`):
- El color es lo que más aporta. CIELab/HSV llega a 68.7 %, frente a 61.1 % con solo las medias y varianzas RGB del curso.
- La textura añade unos 5 puntos.
- La forma sola es débil (45.4 %). Lo esperable, porque casi todos los granos son ovalados.

**Comparación de modelos.** La SVM RBF (75.1 %) y Random Forest (73.5 %) rinden parecido. Ambos superan a k-NN (69.2 %).

**Tamaño en píxeles** (`resultados_con_tamano/`). Agregar área, largo y ancho en píxeles sube la validación cruzada de 73.8 % a 76.9 %. No se usa en el modelo principal porque el tamaño en píxeles depende de la distancia a la cámara y no se traslada a la webcam sin calibrar.

**Limitaciones:**
- Las fotos del dataset tienen fondos y orientaciones algo distintos según la clase. Eso puede inflar las métricas.
- Con la webcam los colores cambiarán. Conviene usar fondo gris claro y luz difusa, o reentrenar con fotos propias.
- `fig9_demo_lote.png` es solo una prueba del modo lote: se armó con imágenes del mismo dataset, por lo que **no** es una validación.
