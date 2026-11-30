# AGENTS.md – el228_cacao_prueba_corte

Instrucciones para agentes de código (Codex, Claude Code, etc.) que trabajen en esta carpeta.

## Contexto
- Proyecto académico del curso EL228 (Procesamiento Avanzado de Señales e Imágenes, UPC). Docente: Dr. Oscar Romero.
- **Objetivo:** clasificar la calidad de granos de cacao con visión clásica (segmentación + características + SVM), según el método del curso (`referencia/curso/svm_granos/`), y hacer una demo con la cámara web.
- **Idioma:** todo en español. Los comentarios, los mensajes de consola y los informes también.

## Comandos
Ejecutar siempre desde `el228_cacao_prueba_corte/`:
```bash
pip install -r codigo/requirements.txt
python codigo/entrenar_cacao.py --datos datos/<archivo>.zip --salida resultados   # entrena y genera figuras
python codigo/entrenar_cacao.py --datos datos/<archivo>.zip --subset "<texto>"     # elegir sub-dataset
python codigo/demo_webcam.py --modelo resultados/modelo_cacao.joblib                # demo en vivo
python codigo/demo_webcam.py --modelo resultados/modelo_cacao.joblib --imagen foto.jpg --sin-ventana
python codigo/analisis_extra.py --csv resultados_corte/caracteristicas.csv --salida resultados_corte/analisis   # curva de aprendizaje, C×gamma, LDA, importancia, ANOVA
```

## Dataset
- **Principal:** *Cocoa Beans* (Kaggle), ya versionado en `../data/raw/Cocoa Beans/`. Tiene 614 imágenes en 6 clases y es el mismo que usa el proyecto de la raíz.
  - Comando: `python codigo/entrenar_cacao.py --datos "../data/raw/Cocoa Beans" --salida resultados`.
  - Resultado de referencia: SVM con 75.1 % en 6 clases y 82.2 % en 4 grupos. Si un cambio empeora estas cifras, hay que justificarlo.
- **Opcional:** el .zip de prueba de corte de Mendeley (doi 10.17632/pcx7mj68yn) en `datos/`. Puede traer zips anidados y 6 sub-datasets derivados del mismo conjunto de granos.
- **No mezclar sub-datasets**: son versiones de los mismos granos y mezclarlos produce fuga de datos. `entrenar_cacao.py` usa solo uno.
- **No hacer commit del dataset ni de las carpetas extraídas** (GitHub rechaza archivos de más de 100 MB). Ya están en `.gitignore`.
- Si la estructura de carpetas no coincide con lo esperado (una carpeta por clase), primero inspeccionarla. Luego ajustar `listar_imagenes()` y `cacao_lib.interpretar_clase()`.

## Diseño que hay que respetar
- **Clasificador principal:** SVM con kernel RBF, uno contra uno, con estandarización, como en `trainClassifierSVM.m`. k-NN y Random Forest son solo comparaciones.
- **Validación:** 70/30 estratificado + validación cruzada de 5 particiones + matriz de confusión, como en `program.m`. Fijar las semillas.
- **Características:** no usar tamaño absoluto en píxeles. Cada grano se normaliza a 256 px (`LADO_NORM`) para que el modelo sirva con la webcam. Si se cambian las características, subir `cacao_lib.VERSION` para invalidar la caché.
- **Figuras:** estilo sobrio, con línea fina, grises y un solo color de acento (`#7a4a2e`). Nada de rellenos pastel, esquinas redondeadas ni exceso de color.
- **Resultados honestos:** reportar las métricas tal como salen, sin redondear a favor. Mencionar el cambio de dominio entre las fotos del dataset (otra cámara y otra iluminación) y la webcam.

## Salidas esperadas en `resultados/`
- `resultados.md`
- `fig1_segmentacion_por_clase.png` … `fig9_demo_lote.png` (fig5 solo existe con el dataset de prueba de corte)
- `resultados_con_tamano/`: misma corrida con `--con-tamano`, que agrega medidas en píxeles. Es solo para comparar, no sirve para la webcam.
- `caracteristicas.csv`
- `modelo_cacao.joblib`

Las figuras, el informe y el modelo sí pueden versionarse. `caracteristicas.csv` también, porque pesa poco.

## Referencia
`referencia/` es material del curso de solo lectura. No modificarlo.
