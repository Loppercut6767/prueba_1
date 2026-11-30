# Resultados - Prueba de corte (Santos et al., 2019)

Sub-dataset: *Enquadrado e Centralizado - Versão 1 - Método A* (`framed_and_centralized_-_version_1_-_method_a.rar`).
Son 1400 imágenes en 14 clases de 100. Se entrenó en el equipo del autor con `entrenar_cacao.py --datos corte_v1 --salida resultados_corte`.

**Columnas:**
- *Validación cruzada*: 5 particiones sobre el 70 % de entrenamiento.
- *Exactitud* y *F1-macro*: medidas sobre el 30 % reservado para validación.

## A. 14 clases originales
| Modelo | Validación cruzada | Exactitud | F1-macro |
|---|---|---|---|
| SVM (RBF) | 72.4 ± 3.4 | 73.6 | 73.5 |
| k-NN (k=5) | 56.9 ± 2.5 | 60.0 | 60.4 |
| Random Forest | 68.7 ± 2.9 | 69.5 | 69.4 |

## B. Grupos de fermentación (6 grupos)
| Modelo | Validación cruzada | Exactitud | F1-macro |
|---|---|---|---|
| SVM (RBF) | 82.0 ± 3.6 | 83.6 | 82.0 |
| k-NN (k=5) | 71.9 ± 2.8 | 75.5 | 74.3 |
| Random Forest | 78.8 ± 2.3 | 83.8 | 82.3 |

## C. Estructura interna (compartimentado vs. en placa)
| Modelo | Validación cruzada | Exactitud | F1-macro |
|---|---|---|---|
| SVM (RBF) | 86.9 ± 2.4 | 88.0 | 88.0 |
| k-NN (k=5) | 83.6 ± 2.7 | 86.3 | 86.3 |
| Random Forest | 84.0 ± 1.9 | 87.3 | 87.3 |

## D. Aporte de cada grupo de características (SVM, 14 clases)
Exactitud media en validación cruzada de 5 particiones.

| Conjunto | N.º de características | Exactitud |
|---|---|---|
| Solo forma | 5 | 19.1 ± 2.2 |
| Solo color RGB (curso) | 6 | 59.6 ± 3.2 |
| Solo color Lab + HSV | 18 | 68.1 ± 1.1 |
| Solo textura | 9 | 49.2 ± 2.3 |
| Color + textura | 33 | 73.9 ± 1.0 |
| Todas | 38 | 73.8 ± 1.6 |

## Observaciones
- **Dónde se confunde la SVM:** casi todos los errores ocurren entre clases de color vecinas (parcialmente violeta, violeta y pardo), y entre la versión en placa y la compartimentada del mismo color (`fig3`).
- **Clases más fáciles:** pizarroso (93 % en ambas estructuras), aplanado (87 %) y blanco (83 %).
- **Matiz verdoso:** las imágenes de esta versión del dataset tienen un tono verdoso en todas las clases (a* medio cerca de −12). Con la webcam los granos se verán más pardos, así que conviene reentrenar con fotos propias o normalizar el balance de blancos.
