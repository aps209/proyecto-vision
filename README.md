# Detección de manzanas con visión por computador clásica

Proyecto final de Visión por Computador I (curso 2026/2027). El sistema recibe
una foto de un manzano y devuelve una máscara binaria con las manzanas **del
árbol situado frente al robot**. Las manzanas de los árboles del fondo y las
caídas en el suelo no cuentan, porque las máscaras de referencia no las
incluyen.

Solo se usan técnicas del temario (temas 2 a 7). No hay redes neuronales.

## Instalación

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Uso del sistema final

```bash
cd src
../.venv/bin/python sistema.py ../dataset_manzanas/imagenes/img_025.png --salida ../salida
```

Por cada imagen se guarda `<nombre>_mascara.png` (0/255) y
`<nombre>_superpuesta.png` (contornos sobre la imagen).

## Reproducir los experimentos

Desde `src/`, en este orden (unos 6 minutos en total):

| Script | Qué hace |
|---|---|
| `eda.py` | Análisis exploratorio y figuras del dataset (`resultados/figuras/0*.png`) |
| `exp1_umbralizacion.py` | Líneas base: Otsu, umbral fijo, adaptativo y k-means, con y sin morfología |
| `exp2_clasificador_pixel.py` | KNN, SVM y Random Forest por píxel, y ablación de características |
| `generar_mapas.py` | Entrena la etapa A y guarda los mapas de probabilidad (*out-of-fold* en entrenamiento) |
| `exp3_regiones.py` | Etapa B: rejilla de umbrales en validación, ablación y modelo final |
| `evaluar_test.py` | Evaluación **única** sobre test y figuras cualitativas |

## Partición de los datos

Las 100 imágenes son fotogramas consecutivos, así que las vecinas son casi
idénticas. Por eso la partición se hace por **bloques de 10 imágenes**, no al
azar (`src/datos.py`):

- **Entrenamiento (50):** imágenes 0–19, 40–49 y 60–79
- **Validación (20):** imágenes 30–39 y 90–99. Aquí se eligen todos los parámetros.
- **Test (30):** imágenes 20–29, 50–59 y 80–89. Solo se usa al final.

Hay dos escenarios: **A** (imágenes 0–65), árboles adultos con manzanas
amarillas; y **B** (imágenes 66–99), árboles jóvenes con manzanas rojas y, al
fondo, árboles con manzanas amarillas sin anotar.

## Pipeline

1. **Etapa A, por píxel** (`caracteristicas.py`, `clasificador_pixel.py`):
   - Suavizado Gaussiano y trabajo a media resolución.
   - Características de color en RGB, HSV, Lab y YCrCb, incluido el índice Cr − Cb.
   - Contexto local mediante medias Gaussianas y diferencias de Gaussianas.
   - Textura: LoG, gradiente de Sobel y desviación típica local. También la posición vertical.
   - Un Random Forest produce el mapa de probabilidad.
2. **Etapa B, por región** (`regiones.py`, `postprocesado.py`):
   - Umbral sobre la probabilidad, seguido de apertura, cierre, relleno de huecos y filtro por área.
   - Watershed sobre la transformada de distancia para separar manzanas pegadas.
   - Descriptores de cada región:
     - forma: momentos, Hu, circularidad, solidez y excentricidad;
     - color y contraste con el entorno;
     - textura: LBP y nitidez;
     - contexto de la imagen.
   - Un Random Forest decide qué regiones son manzanas del árbol de delante.
   - El contorno se refina con el mapa de probabilidad.

## Resultados en test

Métricas por píxel acumuladas sobre las 30 imágenes de test (`resultados/tabla_test.md`):

| Método | Precisión | Recall | F1 | IoU | F1 esc. A | F1 esc. B | Precisión obj. |
|---|---|---|---|---|---|---|---|
| Umbral Cr − Cb + morfología | 0,765 | 0,624 | 0,687 | 0,524 | 0,704 | 0,456 | 0,725 |
| Etapa A (Random Forest por píxel) | 0,813 | 0,702 | 0,754 | 0,605 | 0,763 | 0,590 | 0,783 |
| **Etapa A + B (sistema final)** | 0,765 | 0,774 | **0,770** | **0,626** | **0,772** | **0,710** | **0,839** |

La exactitud no se usa para comparar métodos: la manzana ocupa en torno al 4 %
de los píxeles, así que cualquier método supera el 0,97.
