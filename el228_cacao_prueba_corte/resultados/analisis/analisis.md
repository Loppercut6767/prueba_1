# Analisis adicional - Cocoa Beans

Objetivo: `clase` (6 clases), 38 caracteristicas. Todas las cifras de validacion cruzada (CV) usan 5 particiones sobre el 70 % de entrenamiento.

## Hiperparametros (a3)
- Mejor SVM: C = 100, gamma = 0.001, CV = 76.7 %, exactitud en el 30 % de validacion = 76.8 %.

## Metricas por clase (a1)

| clase         |   precision |   recall |   f1 |   n_validacion |
|:--------------|------------:|---------:|-----:|---------------:|
| Fraccion      |        96.6 |     93.3 | 94.9 |             30 |
| Mohoso        |        90.3 |     87.5 | 88.9 |             32 |
| Partido       |        76.5 |     86.7 | 81.2 |             30 |
| No fermentado |        76.7 |     76.7 | 76.7 |             30 |
| Fermentado    |        61.1 |     68.8 | 64.7 |             32 |
| Entero        |        60   |     48.4 | 53.6 |             31 |

## Curva de aprendizaje (a2)

| Granos de entrenamiento | Exactitud CV (%) |
|---|---|
| 34 | 58.0 |
| 78 | 65.7 |
| 122 | 70.4 |
| 166 | 69.0 |
| 210 | 70.9 |
| 254 | 72.3 |
| 298 | 74.1 |
| 343 | 76.9 |

Pendiente final: 5.2 puntos por cada 100 granos adicionales.

## Proyeccion LDA (a4)
- Los 2 primeros discriminantes explican 73 % y 17 % de la separacion entre clases.

## Importancia por permutacion (a5)

| Caracteristica | Caida de exactitud (puntos %) |
|---|---|
| tex_blackhat_med | 8.2 |
| forma_circularidad | 8.0 |
| lab_meda | 5.3 |
| lab_stdb | 5.2 |
| forma_solidez | 5.2 |
| lab_medb | 2.9 |
| glcm_homogeneity | 2.2 |
| tex_sobel_med | 2.1 |
| hsv_medS | 2.0 |
| lab_tono3 | 2.0 |
| tex_sobel_std | 1.9 |
| rgb_varB | 1.4 |
| tex_laplaciano_var | 1.4 |
| lab_croma | 1.3 |
| lab_stda | 1.2 |

## Seleccion por ANOVA (a6)

| k caracteristicas | Exactitud CV (%) |
|---|---|
| 1 | 36.1 ± 1.8 |
| 2 | 51.1 ± 4.3 |
| 3 | 50.6 ± 4.1 |
| 5 | 55.5 ± 5.7 |
| 8 | 65.7 ± 2.9 |
| 10 | 67.6 ± 3.1 |
| 15 | 72.7 ± 5.3 |
| 20 | 74.6 ± 6.6 |
| 25 | 76.5 ± 7.0 |
| 30 | 76.7 ± 5.8 |
| 38 | 76.7 ± 7.5 |

Las 8 con mayor F: lab_acromatico, lab_medb, lab_croma, lab_meda, hsv_medS, lab_tono3, forma_solidez, forma_circularidad.
Maximo: 76.7 %. Con 25 caracteristicas se queda a 1 punto o menos de ese maximo.

## Conjunto basico de 8 caracteristicas (excentricidad, circularidad, medias y varianzas RGB)
- Con las 8 caracteristicas basicas (sin el area, que este modelo no guarda): CV = 66.4 % ± 3.7, frente a 76.7 % con las 38.