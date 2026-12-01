# Detección de manzanas con visión por computador clásica

Proyecto final de Visión por Computador I (curso 2026/2027). El sistema recibe
una foto de un manzano y devuelve una máscara binaria con las manzanas **del
árbol situado frente al robot**. Las manzanas de los árboles del fondo y las
caídas en el suelo no cuentan, porque las máscaras de referencia no las
incluyen.

Solo se usan técnicas del temario (temas 2 a 7). No hay redes neuronales ni
scikit-learn: los clasificadores son de OpenCV (`cv2.ml`) o están programados
a mano con NumPy.

## Contenido

| Ruta | Qué es |
|---|---|
| `proyecto_manzanas.ipynb` | Todo el código: datos, experimentos, sistema final, test y FiftyOne |
| `dataset_manzanas/` | Conjunto inicial: 100 imágenes con su máscara |
| `dataset_test/` | Test del profesor: 30 imágenes (img_150 a img_179) con su máscara |
| `resultados/` | Modelos, mapas de probabilidad, resultados en JSON, tabla de test y figuras |
| `temario/` | Apuntes de la asignatura |

## Instalación y ejecución

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 proyecto_manzanas.ipynb
```

La ejecución completa tarda unas 3 h 40 min; casi todo es la búsqueda con
Optuna de la etapa A. FiftyOne instala scikit-learn y scikit-image porque los
necesita internamente, pero el código del proyecto no los usa.

Para usar el sistema con fotos nuevas, la sección 12 del notebook
(`detectar_archivos`) guarda por cada foto `<nombre>_mascara.png` (0/255) y
`<nombre>_superpuesta.png` (contornos sobre la imagen) en `salida/`.

## Datos y protocolo

- **Conjunto inicial (100 imágenes):** todo el entrenamiento y todos los
  ajustes. Las imágenes son fotogramas consecutivos, así que se agrupan en
  **10 bloques de 10 imágenes seguidas** y los hiperparámetros se eligen con
  **k-fold por bloques (k = 10)** y Optuna. Los experimentos 1 y 2 usan una
  partición fija: entrenamiento 0–29 y 40–89, validación 30–39 y 90–99.
- **Test del profesor (30 imágenes):** solo se predice y se mide, una vez, al
  final. El notebook comprueba que ninguna imagen está en los dos conjuntos.

El conjunto inicial tiene dos escenarios: **A** (imágenes 0–65), árboles
adultos con manzanas amarillas; y **B** (66–99), árboles jóvenes con manzanas
rojas y, al fondo, árboles con manzanas amarillas sin anotar.

## Pipeline

1. **Preprocesado:** máscara de cielo y tierra por color en HSV (umbrales
   elegidos con Optuna) y probabilidad de hoja frente a manzana por gradiente
   (degradado de color en Lab + gradiente de Sobel).
2. **Etapa A, por píxel:** 38 características (color, contexto con medias y
   diferencias de Gaussianas, textura, probabilidad por gradiente y posición).
   Se compararon 6 modelos: ensemble de histogramas, KNN, SVM lineal, SVM RBF,
   árbol de decisión y Random Forest. Optuna eligió el **Random Forest**
   (150 árboles, profundidad 22) frente a la SVM RBF con k-fold.
3. **Etapa B, por región:** umbral, morfología y Watershed sobre la
   transformada de distancia; 304 descriptores por región (forma, color,
   textura LBP, nitidez y contexto de la imagen); un segundo Random Forest
   decide qué regiones son manzanas del árbol de delante.

## Versión 2: cambio posterior al test (declarado)

La versión 1 resultó demasiado estricta con imágenes distintas a las de
entrenamiento: en las imágenes de test 166–179 casi no marcaba nada (recall
0,008). La versión 2 cambia cómo se ajusta el sistema para que sea menos
estricto, sacrificando algo de precisión en el conjunto inicial:

1. **Criterio de ajuste F-beta con β = 2** en lugar de F1, en todas las
   búsquedas con Optuna (Etapa A, solo Etapa A y Etapa B). El recall pesa el
   doble que la precisión. La constante es `BETA`, en la sección 2 del
   notebook.
2. **Máscara de cielo y tierra más conservadora:** como mucho quita el 0,1 %
   de la manzana de entrenamiento (antes, el 0,5 %). La constante es
   `PERDIDA_MAX_MANZANA`, en la sección 4.1.
3. **Rangos de búsqueda más amplios hacia abajo:** umbral de candidatas desde
   0,2 (antes 0,3) y umbral de aceptación de regiones desde 0,1 (antes 0,2).

Los valores concretos los vuelve a elegir Optuna con el k-fold sobre el
conjunto inicial, no mirando el test. Pero el cambio se decidió después de
ver el test, así que el resultado de la versión 2 en el test no es una medida
imparcial, y así se declara en el notebook. Los resultados de la versión 1
están guardados en `resultados/v1_criterio_f1/`; al ejecutar el notebook, la
sección 9 compara las dos versiones en k-fold y la sección 11 en el test
(`resultados/tabla_test_v1_v2.md`).

**Estado:** el código de la versión 2 está preparado, pero el notebook aún no
se ha vuelto a ejecutar. Las cifras de abajo son de la versión 1.

## Resultados (versión 1, criterio F1)

En k-fold sobre el conjunto inicial, el sistema final saca **F1 0,772**.

En el test del profesor (`resultados/v1_criterio_f1/tabla_test.md`), métricas por píxel:

| Método | F1, img 150–165 | F1, img 166–179 | F1, las 30 | IoU, las 30 |
|---|---|---|---|---|
| Umbral Cr − Cb + morfología | 0,606 | 0,074 | 0,399 | 0,250 |
| Etapa A (Random Forest por píxel) | 0,666 | 0,001 | 0,423 | 0,269 |
| **Etapa A + B (sistema final)** | **0,735** | 0,016 | **0,468** | **0,306** |

Las imágenes 150–165 son de una plantación como la del escenario B, y el
resultado es coherente con el k-fold. Las 166–179 son de otra plantación, con
manzanas rojo oscuro en sombra o a contraluz (brillo mediano 45 sobre 255,
frente a 150–200 en entrenamiento). Ningún método basado en color las
reconoce. La versión 1 no se ajustó después de ver el test.

La exactitud no se usa para comparar métodos: la manzana ocupa en torno al 4 %
de los píxeles, así que cualquier método supera el 0,97.

