# Analisis adicional - Prueba de corte

Objetivo: `clase` (14 clases), 38 caracteristicas. Todas las cifras de validacion cruzada (CV) usan 5 particiones sobre el 70 % de entrenamiento.

## Hiperparametros (a3)
- Mejor SVM: C = 1000, gamma = 0.0003, CV = 74.1 %, exactitud en el 30 % de validacion = 72.9 %.

## Metricas por clase (a1)

| clase                                |   precision |   recall |   f1 |   n_validacion |
|:-------------------------------------|------------:|---------:|-----:|---------------:|
| En placa pizarroso                   |        96.6 |     93.3 | 94.9 |             30 |
| Compartimentado pizarroso            |        87.5 |     93.3 | 90.3 |             30 |
| Aplanado                             |        86.7 |     86.7 | 86.7 |             30 |
| Mohoso                               |        88.9 |     80   | 84.2 |             30 |
| Compartimentado violeta              |        80   |     80   | 80   |             30 |
| Aglutinado                           |        72.2 |     86.7 | 78.8 |             30 |
| En placa blanco                      |        75.9 |     73.3 | 74.6 |             30 |
| Compartimentado pardo                |        71.9 |     76.7 | 74.2 |             30 |
| Compartimentado blanco               |        65.8 |     83.3 | 73.5 |             30 |
| Quebradizo                           |        74.1 |     66.7 | 70.2 |             30 |
| En placa violeta                     |        76   |     63.3 | 69.1 |             30 |
| Compartimentado parcialmente violeta |        48.7 |     63.3 | 55.1 |             30 |
| En placa pardo                       |        68.8 |     36.7 | 47.8 |             30 |
| En placa parcialmente violeta        |        36.7 |     36.7 | 36.7 |             30 |

## Curva de aprendizaje (a2)

| Granos de entrenamiento | Exactitud CV (%) |
|---|---|
| 78 | 51.0 |
| 179 | 61.4 |
| 280 | 65.0 |
| 380 | 67.8 |
| 481 | 70.0 |
| 582 | 70.2 |
| 683 | 72.1 |
| 784 | 74.1 |

Pendiente final: 1.9 puntos por cada 100 granos adicionales.

## Proyeccion LDA (a4)
- Los 2 primeros discriminantes explican 36 % y 26 % de la separacion entre clases.

## Importancia por permutacion (a5)

| Caracteristica | Caida de exactitud (puntos %) |
|---|---|
| lab_meda | 12.7 |
| lab_stda | 10.7 |
| hsv_medS | 8.7 |
| tex_sobel_std | 8.2 |
| lab_tono4 | 7.2 |
| lab_tono5 | 7.2 |
| rgb_medB | 7.1 |
| lab_p10L | 6.7 |
| lab_stdb | 6.4 |
| glcm_energy | 5.6 |
| tex_sobel_med | 4.9 |
| glcm_homogeneity | 4.5 |
| lab_croma | 4.2 |
| tex_laplaciano_var | 3.7 |
| rgb_varB | 3.7 |

## Seleccion por ANOVA (a6)

| k caracteristicas | Exactitud CV (%) |
|---|---|
| 1 | 20.3 ± 1.3 |
| 2 | 32.7 ± 1.2 |
| 3 | 44.7 ± 3.1 |
| 5 | 47.7 ± 2.8 |
| 8 | 61.5 ± 3.7 |
| 10 | 61.2 ± 3.5 |
| 15 | 67.3 ± 2.0 |
| 20 | 70.4 ± 2.5 |
| 25 | 72.2 ± 1.2 |
| 30 | 75.9 ± 2.9 |
| 38 | 74.1 ± 2.9 |

Las 8 con mayor F: lab_medb, hsv_medS, lab_croma, lab_tono4, lab_tono5, lab_p10L, rgb_medR, tex_sobel_std.
Maximo: 75.9 %. Con 30 caracteristicas se queda a 1 punto o menos de ese maximo.

## Conjunto basico de 8 caracteristicas (excentricidad, circularidad, medias y varianzas RGB)
- Con las 8 caracteristicas basicas (sin el area, que este modelo no guarda): CV = 58.3 % ± 3.4, frente a 74.1 % con las 38.