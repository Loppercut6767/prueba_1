function [trainedClassifier, validationAccuracy] = trainClassifierSVM(datasetTable)
% Extraer predictores y respuestas
predictorNames = {'area', 'excentricidad', 'circularidad', 'medR', 'medG', 'medB', 'varR', 'varG', 'varB'};
predictors = datasetTable(:,predictorNames);
predictors = table2array(varfun(@double, predictors));
response = datasetTable.etiqueta;

%ENTRENAMIENTO
%Por default itera 1e6 veces
%Se define la funcion de kernel
%fitcecoc es para la clasificacion muliticlase y se define el método one vs one
template = templateSVM('KernelFunction', 'rbf', 'KernelScale', 'auto', 'BoxConstraint', 1, 'Standardize', 1);
trainedClassifier = fitcecoc(predictors, response, 'Learners', template, 'Coding', 'onevsone', 'PredictorNames', {'area' 'excentricidad' 'circularidad' 'medR' 'medG' 'medB' 'varR' 'varG' 'varB'}, 'ResponseName', 'etiqueta', 'ClassNames', {'garbanzo' 'lentejas' 'trigo'});

% Validación cruzada
partitionedModel = crossval(trainedClassifier, 'KFold', 5);

% Calcula la precisión de la validación
validationAccuracy = 1 - kfoldLoss(partitionedModel, 'LossFun', 'ClassifError');
