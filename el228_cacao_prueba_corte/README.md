# EL228 – Calidad de granos de cacao por prueba de corte

Proyecto del curso **Procesamiento Avanzado de Señales e Imágenes (EL228, UPC, 2026-2)**.
El programa clasifica granos de cacao cortados a partir de su imagen. Se entrena con un dataset público y luego evalúa un lote de granos en vivo con la cámara web.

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

## Dataset
Santos, F. A., Palmeira, E. S., & Jesus, G. J. (2019). *An image dataset of cut-test-classified cocoa beans*. Data in Brief, 24, 103916.
- Descarga: https://data.mendeley.com/datasets/pcx7mj68yn (licencia CC BY 4.0).
- Contenido: 14 clases con 100 imágenes cada una. Las clases son compartimentado o en placa en cinco colores (pardo, blanco, parcialmente violeta, violeta, pizarroso), más mohoso, aplanado, quebradizo y aglutinado.

## Uso rápido
```bash
cd el228_cacao_prueba_corte
pip install -r codigo/requirements.txt
python codigo/entrenar_cacao.py --datos datos/<archivo>.zip --salida resultados
python codigo/demo_webcam.py --modelo resultados/modelo_cacao.joblib
```

## Notas sobre la referencia
- De `EL228-UNIDAD2-PDI-8-Mejora_Espacial_Imagen.pdf` solo había una copia en texto en el proyecto, no el PDF original, así que no se incluyó. Si lo necesitas, súbelo a `referencia/curso/diapositivas/`.
- `Preguntas-Respuestas-SVM.md` es el texto del .docx original.
- En los scripts `.m` del docente se corrigieron las tildes que se habían perdido por la codificación.
