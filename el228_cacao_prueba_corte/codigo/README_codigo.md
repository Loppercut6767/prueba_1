# Calidad de granos de cacao por prueba de corte (Python + webcam)

Proyecto del curso EL228 – Procesamiento Avanzado de Señales e Imágenes (UPC).

## Qué hace
1. **Entrena** un clasificador con el dataset público de Santos et al. (2019). Son 14 clases de prueba de corte, con 100 imágenes por clase.
2. **Evalúa** tres tareas: las 14 clases, el grado de fermentación (6 grupos) y la estructura interna (compartimentado vs. en placa).
3. **Demo con la webcam:** analiza un lote de granos cortados, cuenta los granos por grupo y decide si el lote se acepta o se rechaza.

## Cadena de procesamiento (temas del curso)
| Etapa | Técnica |
|---|---|
| Submuestreo | Reducción a 640 px y normalización de cada grano a 256 px |
| Segmentación | Distancia de color al fondo (CIELab) + binarización de Otsu |
| Morfología y etiquetado | Apertura, cierre, relleno de huecos, componentes conexas |
| Forma | Circularidad, excentricidad, solidez, relación de aspecto, extensión |
| Color | Medias y varianzas R, G, B (como en `trainClassifierSVM.m`), CIELab, HSV, histograma de tono |
| Textura | Sobel, Laplaciano, black-hat (grietas), matriz de co-ocurrencia GLCM |
| Clasificación | SVM RBF uno contra uno (búsqueda de C y gamma), comparada con k-NN y Random Forest |
| Validación | 70/30 estratificado + validación cruzada de 5 particiones, matriz de confusión |

## Instalación
```
pip install opencv-python scikit-learn scikit-image pandas matplotlib joblib tabulate
```

## Uso
1. Descarga el dataset desde https://data.mendeley.com/datasets/pcx7mj68yn (botón "Download All").
2. Entrena el modelo:
   ```
   python entrenar_cacao.py --datos ruta/al/archivo.zip
   ```
   Si el zip trae varios sub-datasets, el script los lista y usa el más grande. Para elegir otro, agrega `--subset <texto>`. Todos los resultados quedan en `resultados/`.
3. Prueba con la webcam:
   ```
   python demo_webcam.py
   ```
   Para analizar una foto en lugar de la cámara, usa `python demo_webcam.py --imagen foto.jpg`.

## Archivos que se generan en `resultados/`
- `resultados.md`: tablas de exactitud y F1 de cada experimento.
- `fig1` a `fig8`: segmentación, espacio de color, matrices de confusión, aporte de cada grupo de características, comparación de modelos y ejemplos de errores.
- `modelo_cacao.joblib`: el modelo que usa la demo con la webcam.

## Advertencias
- **Distinta cámara, distinta luz.** El dataset se tomó con una cámara Sony, dentro de una caja con LEDs. Con la webcam los colores cambian, así que usa fondo liso y luz difusa.
- **Si la demo falla mucho, reentrena con fotos propias.** Toma unas cuantas fotos de granos ya clasificados con la webcam, agrégalas en carpetas por clase y vuelve a entrenar.
- **Los umbrales para aceptar el lote son ejemplos.** Ajústalos a la norma de calidad que uses.
