# Preguntas y respuestas - SVM (texto extraído de Preguntas-Respuestas-SVM(1).docx)

1.- ¿Cómo compruebo que la maquina verdaderamente se está entrenando?

- Para visualizar el entrenamiento de la máquina, se debe colocar como parámetros (...,'Verbose',2 o 1) al final de la función fitcecoc, que es la que ejecuta el entrenamiento incorporando la plantilla de SVM. Se visualiza el entrenamiento por SVM binarios, cuya cantidad depende del número de clases.

2.- ¿Cómo es que matriz de confusión me permite determinar la clase de un objeto identificado?

- La matriz de confusión permite visualizar gráficamente el rendimiento de la máquina y sirve para ver si se está confundiendo de clase. Lo que en sí determina la clase de un objeto es la red entrenada, ya que las salidas son etiquetas predecidas. Por cada dato de entrada se genera una etiqueta de salida de las diferentes clases. La matriz de confusión sirve para visualizar, a partir de las etiquetas obtenidas, si hay una mala predicción de la clase.

¿Donde se ingresa los nuevos datos una vez que ya fue entrenada la máquina?

- Para estimar nuevos datos se debe usar predict(trainedClassifier, T{:,trainedClassifier.PredictorNames}); donde trainedClassifier es el nombre de la red entrenada y T son los nuevos datos. Es importante que los nuevos datos se ingresen en formato tabla.
