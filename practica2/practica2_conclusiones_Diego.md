# Aprendizajes durante la prueba de clasificación multietiqueta

## Contexto:

El planteamiento inicila consistía en lo siguiente:

- Tipo de clasificación: multietiqueta (`03_06_MultiLabeltorch`) con 5 etiquetas `[spades, hearts, diamonds, clubs, figure]`, como un array asíganando el valor "1" a la posición que cumple la condición. Cada clasificación del dataset: se optiene del nombre la carpeta, para no reorganizar el dataset.
- En cuanto a las **`figure`**  consideramos "as, J, Q, K y joker". El joker es `[0, 0, 0, 0, 1]`: es la única carta sin palo.## Aprendizajes

1. Resultado en test: F1 micro 0.9812, F1 macro 0.9814, exact match 0.9547 (253 de 265 cartas), FP 7 / FN 6.
2. Data agumentation Empeoraba los resultados, ya que a pesar de que apicaos rotacioness ±15°, perspectiva, desplazamiento/zoom ±10 % y brillo/contraste. Dato que los conjuntos de val y train vienen ya encuadrados y preprocesados, hacer esta serie de modificaciones, solo añadía ruido y empeoraba los resulatados:

- sin augmentation: F1 0.9797 en validación.
- con augmentation: F1 0.9307 en validación.

3. La mayoría de errores son falsos negativos, y se concentran en `clubs`, `figure` y el joker
4. Optuna ayudó a encontra los hyperparametros buscados.
5. Patience = 10 encontramos el punto dulce de entrenamiento
