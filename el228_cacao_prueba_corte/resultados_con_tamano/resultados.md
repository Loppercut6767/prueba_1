# Resultados - Calidad de granos de cacao (Cocoa Beans, con tamano en px)

Imagenes procesadas: 614  |  clases: 6  |  caracteristicas: 41

cv_media / cv_std: validacion cruzada 5-fold sobre el 70 % (en %). test_acc / test_f1: exactitud y F1-macro sobre el 30 % reservado (en %).

## A. 6 clases originales

| modelo        |   cv_media |   cv_std |   test_acc |   test_f1 | params                             |
|:--------------|-----------:|---------:|-----------:|----------:|:-----------------------------------|
| SVM (RBF)     |       74.8 |      2.6 |       76.8 |      76.5 | {'svc__C': 10, 'svc__gamma': 0.01} |
| k-NN (k=5)    |       63.6 |      1.9 |       70.8 |      71.1 | -                                  |
| Random Forest |       77.9 |      3.2 |       75.7 |      75.7 | -                                  |

## B. Grupos de calidad (4 grupos)

| modelo        |   cv_media |   cv_std |   test_acc |   test_f1 | params                             |
|:--------------|-----------:|---------:|-----------:|----------:|:-----------------------------------|
| SVM (RBF)     |       77.9 |      3.2 |       81.6 |      73.8 | {'svc__C': 10, 'svc__gamma': 0.01} |
| k-NN (k=5)    |       75.1 |      4.1 |       76.8 |      68.6 | -                                  |
| Random Forest |       81.1 |      5.1 |       82.2 |      75.4 | -                                  |

## D. Aporte de cada grupo de caracteristicas (SVM, 6 clases)

| conjunto               |   n_caract |   cv_media |   cv_std |
|:-----------------------|-----------:|-----------:|---------:|
| Solo forma             |          5 |       45.4 |      3.6 |
| Solo tamano (px)       |          3 |       48.1 |      4   |
| Solo color RGB (curso) |          6 |       61.1 |      3.6 |
| Solo color Lab + HSV   |         18 |       68.7 |      2.4 |
| Solo textura           |          9 |       54.4 |      5.4 |
| Color + textura        |         33 |       73.3 |      4   |
| Todas                  |         41 |       76.9 |      3.7 |
