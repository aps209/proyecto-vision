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
| `dataset_test/` | Test: 30 imágenes (img_150 a img_179) con su máscara |
| `resultados/` | Modelos, mapas de probabilidad, resultados en JSON, tablas de test y figuras |
| `memoria/` | Memoria del proyecto (`memoria.tex` y `memoria.pdf`) y sus figuras |

## Instalación y ejecución

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 proyecto_manzanas.ipynb
```

La ejecución completa tarda alrededor de 1 h 50 min; casi todo es la búsqueda
con Optuna de la etapa A. Necesita que existan `resultados/v1_criterio_f1/` y
`resultados/v2_fbeta/`, que guardan las versiones anteriores para compararlas. FiftyOne instala scikit-learn y scikit-image porque los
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
- **Test (30 imágenes):** solo se predice y se mide, una vez, al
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
   árbol de decisión y Random Forest. Con el criterio F-beta (versiones 2 y
   3), Optuna eligió la **SVM RBF** (C ≈ 9,7) frente al Random Forest con
   k-fold. En la versión 1, con F1, había ganado el Random Forest.
3. **Etapa B, por región:** umbral, morfología y Watershed sobre la
   transformada de distancia; 304 descriptores por región (forma, color,
   textura LBP, nitidez y contexto de la imagen); un Random Forest (200
   árboles, profundidad 22) decide qué regiones son manzanas del árbol de
   delante.

## Versiones posteriores al test (declaradas)

La versión 1 resultó demasiado estricta con imágenes distintas a las de
entrenamiento: en las imágenes de test 166–179 casi no marcaba nada (recall
0,008). Después de ver ese resultado se hicieron dos versiones más.

**Versión 2: ajustar para encontrar más manzana.**

1. **Criterio de ajuste F-beta con β = 2** en lugar de F1, en todas las
   búsquedas con Optuna (Etapa A, solo Etapa A y Etapa B). El recall pesa el
   doble que la precisión. La constante es `BETA`, en la sección 2 del
   notebook.
2. **Máscara de cielo y tierra más conservadora:** como mucho quita el 0,1 %
   de la manzana de entrenamiento (antes, el 0,5 %). La constante es
   `PERDIDA_MAX_MANZANA`, en la sección 4.1.
3. **Rangos de búsqueda más amplios hacia abajo:** umbral de candidatas desde
   0,2 (antes 0,3) y umbral de aceptación de regiones desde 0,1 (antes 0,2).

**Versión 3: mover el punto de trabajo (sistema final).** Mantiene los modelos
de la versión 2 y solo baja dos umbrales: el de candidatas (sobre la
probabilidad de la Etapa A) y el de aceptación de regiones (Etapa B). La regla
se fijó antes de ejecutar y solo usa el k-fold: entre los puntos con recall
≥ 0,90 (`RECALL_MIN`), el de mayor precisión. Eligió **candidatas 0,40 y
regiones 0,20** (antes 0,5 y 0,3). Está al final de la sección 9 del notebook.

Los valores concretos los eligen Optuna o la regla de la versión 3 con el
k-fold sobre el conjunto inicial, no mirando el test. Pero los cambios se
decidieron después de ver el test, así que las cifras de test de las versiones
2 y 3 no son una medida imparcial; la única limpia es la de la versión 1. Antes
de fijar la regla de la versión 3 se hizo además un barrido descriptivo de los
dos umbrales sobre el test, para saber si aflojar los filtros bastaba para
llegar a un F1 de 0,4 en las imágenes 166–179 (no bastaba: unos 0,35 como
máximo). Los resultados de las versiones 1 y 2 están guardados en
`resultados/v1_criterio_f1/` y `resultados/v2_fbeta/`.

## Resultados

Sistema final (Etapa A + B) por versión, F1 por píxel
(`resultados/tabla_test_versiones.md`):

| Versión | K-fold (100 imágenes) | Test 150–165 | Test 166–179 | Test, las 30 | IoU, las 30 |
|---|---|---|---|---|---|
| 1 (F1) | **0,772** | **0,735** | 0,016 | 0,468 | 0,306 |
| 2 (F-beta, β = 2) | 0,753 | 0,669 | 0,178 | 0,497 | 0,330 |
| **3 (permisiva, final)** | 0,710 | 0,624 | **0,286** | **0,501** | **0,334** |

En el k-fold, la versión 3 tiene precisión 0,585 y recall 0,903.

Métodos de la versión 3 en el test (`resultados/tabla_test.md`):

| Método | F1, img 150–165 | F1, img 166–179 | F1, las 30 | IoU, las 30 |
|---|---|---|---|---|
| Umbral Cr − Cb + morfología | 0,606 | 0,074 | 0,399 | 0,250 |
| Etapa A (SVM RBF por píxel) | **0,656** | 0,223 | 0,495 | 0,329 |
| **Etapa A + B (sistema final)** | 0,624 | **0,286** | **0,501** | **0,334** |

Las imágenes 150–165 son de una plantación como la del escenario B. Las
166–179 son de otra plantación, con manzanas rojo oscuro en sombra o a
contraluz (brillo mediano 45 sobre 255, frente a 150–200 en entrenamiento). La
versión 3 detecta algo en ellas, donde la versión 1 casi no marcaba nada, a
cambio de perder precisión con buena luz (la precisión por objeto en 150–165
baja de 0,90 a 0,43). El límite está en la probabilidad de la Etapa A con poca
luz, no en los filtros; mejorarlo exigiría normalizar la iluminación, que queda
como trabajo futuro.

La exactitud no se usa para comparar métodos: la manzana ocupa en torno al 4 %
de los píxeles, así que cualquier método supera el 0,97.
