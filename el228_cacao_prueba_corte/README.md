# EL228 – Calidad de granos de cacao con visión clásica y webcam

Proyecto del curso **Procesamiento Avanzado de Señales e Imágenes (EL228, UPC, 2026-2)**.
El programa clasifica granos de cacao a partir de su imagen con segmentación, características y SVM. Se entrena con un dataset público y luego evalúa un lote de granos en vivo con la cámara web.

La carpeta se llama `..._prueba_corte` porque esa era la idea inicial. El dataset de prueba de corte no se pudo descargar, así que se usó *Cocoa Beans*, como se explica abajo.

> Esta carpeta es independiente del proyecto de morfología que está en la raíz del repositorio (`modelo_actual/`, `modelo_yolo/`). No comparte código ni dependencias con él.

## Estructura
```
el228_cacao_prueba_corte/
├── AGENTS.md                 # instrucciones para Codex / agentes de código
├── codigo/
│   ├── cacao_lib.py          # segmentación + extracción de características
│   ├── entrenar_cacao.py     # entrenamiento, evaluación, figuras e informe
│   ├── demo_webcam.py        # evaluación de un lote con la cámara web
│   ├── requirements.txt
│   └── README_codigo.md      # explicación detallada del pipeline
├── datos/                    # aquí va el .zip del dataset (no se versiona)
├── resultados/               # se crea al entrenar
└── referencia/               # material del curso usado como referencia
    ├── curso/
    │   ├── diapositivas/     # teoría: muestreo, color, video, resolución,
    │   │                     # etiquetado, geometría/centro de masa, filtros…
    │   ├── practicas/        # PC1, simulacro PC2, PC3, actividad semana 6
    │   ├── scripts_matlab/   # ejercicios del docente (.m) + eje_CMY.py
    │   ├── svm_granos/       # clasificador SVM del curso (garbanzo/lenteja/trigo)
    │   └── programas_rar/    # programas del docente comprimidos
    └── pc3_esteganografia/   # solución PC3 (MATLAB y Python) + insumos
```

## Dataset usado: Cocoa Beans (Kaggle)
Ya está en el repositorio, en `../data/raw/Cocoa Beans/`, así que no hay que descargar nada.
- Página: https://www.kaggle.com/datasets/khawaritzmiabdallah/cocoa-beans-image-dataset
- Cita: Adhitya, Y.; Prakosa, S.W.; Köppen, M.; Leu, J.-S. (2020). Feature Extraction for Cocoa Bean Digital Image Classification Prediction for Smart Farming Application. *Agronomy*, 10, 1642.
- 614 imágenes de granos enteros vistos por fuera, un grano por imagen.
- 6 clases: fermentado, no fermentado, mohoso, partido, fracción y entero.
- Para el informe y la demo se agrupan en 4 categorías: entero (sano), bien fermentado, no fermentado y defectuoso.

**Resultados** (detalle en `resultados/resultados.md`):

| Tarea | SVM RBF (validación 30 %) |
|---|---|
| 6 clases | 75.1 % |
| 4 grupos de calidad | 82.2 % (los defectuosos se reconocen en un 97 %) |

**Resultados con el dataset de prueba de corte** (Mendeley, versión *Enquadrado e Centralizado - Versão 1 - Método A*, 1400 imágenes). Están en `resultados_corte/`:

| Tarea | SVM RBF (validación 30 %) |
|---|---|
| 14 clases | 73.6 % |
| 6 grupos de fermentación | 83.6 % |
| Compartimentado vs. en placa | 88.0 % |

## Dataset de prueba de corte (Mendeley)
Se descarga desde la página y trae 6 archivos `.rar`. Hay que descomprimir uno solo (por ejemplo, `framed_and_centralized_-_version_1_-_method_a.rar`) en `corte_v1/` y ejecutar `python codigo/entrenar_cacao.py --datos corte_v1 --salida resultados_corte`.
- Referencia: Santos, F. A., Palmeira, E. S., & Jesus, G. J. (2019). *An image dataset of cut-test-classified cocoa beans*. Data in Brief, 24, 103916.
- Descarga: https://data.mendeley.com/datasets/pcx7mj68yn (licencia CC BY 4.0).
- Contenido: 14 clases con 100 imágenes cada una.

## Uso rápido
```bash
cd el228_cacao_prueba_corte
pip install -r codigo/requirements.txt
python codigo/entrenar_cacao.py --datos "../data/raw/Cocoa Beans" --salida resultados
python codigo/demo_webcam.py --modelo resultados/modelo_cacao.joblib
# Análisis adicional a partir de caracteristicas.csv (no vuelve a procesar imágenes):
python codigo/analisis_extra.py --csv resultados_corte/caracteristicas.csv --salida resultados_corte/analisis --nombre "Prueba de corte"
# Opcional, si se consigue el de Mendeley:
# python codigo/entrenar_cacao.py --datos datos/<archivo>.zip --salida resultados_corte
```

## Notas sobre la referencia
- De `EL228-UNIDAD2-PDI-8-Mejora_Espacial_Imagen.pdf` solo había una copia en texto en el proyecto, no el PDF original, así que no se incluyó. Si lo necesitas, súbelo a `referencia/curso/diapositivas/`.
- `Preguntas-Respuestas-SVM.md` es el texto del .docx original.
- En los scripts `.m` del docente se corrigieron las tildes que se habían perdido por la codificación.
