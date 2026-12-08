# Bitácora del proyecto: decisiones, errores y aprendizajes

Este archivo cuenta la historia del proyecto para la memoria y para la defensa: qué decidimos, en qué nos
equivocamos y qué aprendimos. Las cifras salen de `resultados/` (v1 en `resultados/v1_criterio_f1/`, v2 en
`resultados/v2_fbeta/`). La sección de la memoria que recoge esta historia es «Desarrollo después del test:
decisiones, fallos y correcciones» (`memoria/memoria.tex`).

> **Regla que atraviesa toda la historia.** El profesor pidió elegir los hiperparámetros con k-fold sobre las
> 100 imágenes iniciales y usar su test (img_150 a img_179) solo al final, sin ajustar nada con él.
> La v1 cumple la regla al pie de la letra. La v2 y la v3 se decidieron **después de ver el test** y así se
> declaran. La cifra imparcial del test es la de la v1.

---

## 1. Cronología

### 1.1 Versión 1: criterio F1 (24–25 nov)
- **Pipeline:**
  - Máscara de cielo y tierra.
  - Probabilidad por gradiente.
  - Etapa A: clasificador por píxel con 38 características.
  - Etapa B: candidatas con Watershed y un Random Forest de regiones con 304 descriptores.
- **Protocolo:** k-fold por bloques de 10 imágenes seguidas (k = 10) con Optuna, maximizando el F1. Ganó el **Random Forest** en la Etapa A.
- **K-fold:** F1 0,772 (P 0,794, R 0,751).
- **Test, una sola vez:**

  | Imágenes | F1 | Comentario |
  |---|---|---|
  | 150–165 | 0,735 | Plantación parecida al escenario B, coherente con el k-fold |
  | 166–179 | 0,016 | Otra plantación: manzanas rojo oscuro en sombra o a contraluz (brillo mediano 45/255, frente a 150–200 en entrenamiento). Recall 0,008 |
  | las 30 | 0,468 | IoU 0,306 |

### 1.2 Versión 2: criterio F-beta (decidida el 1 dic, ejecutada el 6 dic)
- **Motivo:** el profesor pidió mejorar algo. La v1 era demasiado estricta con imágenes distintas a las de entrenamiento.
- **Cambios:**
  - Optuna con F-beta, β = 2: el recall pesa el doble.
  - La máscara de cielo y tierra quita como mucho el 0,1 % de la manzana (antes el 0,5 %).
  - Rangos de búsqueda de los umbrales más bajos.
- **Descartado ese día:** el experimento de iluminación (gamma, CLAHE, aumento de datos).
- **Ejecución:** 6 dic, de 15:12 a 16:33, sin errores. Unos 80 min, frente a las 3 h 40 min de la v1, porque la SVM entrena mucho más rápido que el Random Forest.
- **Qué eligió Optuna:**
  - **SVM RBF** en la Etapa A (C = 9,7), con F-beta 0,789 frente a 0,779 del Random Forest.
  - Máscara: pierde el 0,07 % de la manzana y quita el 11,2 % del fondo.
  - Etapa B: umbral de candidatas 0,5 y umbral de regiones 0,3.

| | K-fold P | K-fold R | K-fold F1 | Test F1 150–165 | Test F1 166–179 | Test F1, las 30 |
|---|---|---|---|---|---|---|
| v1 | 0,794 | 0,751 | **0,772** | **0,735** | 0,016 | 0,468 |
| v2 | 0,665 | **0,867** | 0,753 | 0,669 | **0,178** | **0,497** |

**Lectura:** la v2 cambia precisión por recall. Gana en la plantación nueva y en el conjunto de las 30 imágenes, y pierde en las de buena luz.

### 1.3 ¿Se puede mejorar el test sin hacerle un traje? (6 dic)
Lo discutimos antes de tocar nada. Un cambio posterior al test es aceptable si cumple cuatro condiciones:
1. El motivo no depende del test. Por ejemplo, un robot de campo trabaja con cualquier luz.
2. Se elige y se ajusta solo con el k-fold del conjunto inicial.
3. La regla de aceptación se fija antes.
4. Se mide en el test una sola vez y se publica el resultado, salga bien o mal.

Aun así, la cifra del test deja de ser imparcial, porque saber cómo son las imágenes 166–179 guía qué se prueba.

### 1.4 Indicación del profesor (6 dic)
> Es obvio que las imágenes del test van a salir peor y no hay que hacerle un traje al conjunto. Pero sí hay
> que bajar los estándares para que el modelo reconozca algo a contraluz, aunque baje la calidad con buena
> luz: filtros más permisivos, buscando un F1 de unos 0,4 en esas imágenes. *(Indicación transmitida por el autor.)*

### 1.5 Diagnóstico: dónde se pierden las manzanas a contraluz (v2, test 166–179)
Primero medimos etapa por etapa, antes de cambiar nada:

| Paso | 166–179 | 150–165 (referencia) |
|---|---|---|
| Manzana quitada por la máscara de cielo y tierra | 1,3 % | 0,0 % |
| Probabilidad de la Etapa A en píxeles de manzana (mediana) | **0,21** | 0,82 |
| Recall de la Etapa A con umbral 0,5 (sin morfología) | 0,205 | 0,824 |
| Recall después de las candidatas (umbral 0,5, área ≥ 80) | 0,191 | 0,806 |
| Recall después de la Etapa B (umbral 0,3) | **0,101** (P 0,723) | 0,767 (P 0,594) |

**Conclusión:** el cuello de botella no son los filtros, sino la Etapa A. Con poca luz, la probabilidad de
las manzanas se mezcla con la del fondo: con cualquier umbral, la Etapa A sola no pasa de F1 ≈ 0,29 en 166–179.

### 1.6 Barrido de viabilidad sobre el test (declarado: descriptivo, no para elegir)
Para saber si el 0,4 era alcanzable aflojando solo los filtros, probamos sobre el test los umbrales de
candidatas, el área mínima y los umbrales de regiones y de refinado. Se usó el modelo de regiones de la v2,
entrenado con el umbral de candidatas 0,5. Filas representativas:

| Candidatas | Regiones | F1 166–179 | F1 150–165 | F1, las 30 |
|---|---|---|---|---|
| 0,5 | 0,3 (v2) | 0,178 | 0,669 | 0,497 |
| 0,5 | 0,2 | 0,278 | 0,650 | 0,514 |
| **0,4** | **0,2** | **0,350** | 0,619 | 0,519 |
| 0,3 | 0,2 | 0,331 | 0,535 | 0,453 |
| 0,2 | 0,2 | 0,194 | 0,420 | 0,298 |

**Conclusión:** aflojando solo los filtros, el máximo en 166–179 es unos **0,35**. A partir de ahí entra
tanto fondo que el F1 vuelve a bajar. El área mínima y el refinado apenas influyen.

### 1.7 Barrido en el k-fold (legítimo: solo el conjunto inicial)
Mismos umbrales, evaluados con el k-fold por bloques de las 100 imágenes y el modelo de regiones de la v2,
reentrenado en cada fold. Se interrumpió en el umbral de candidatas 0,35 porque se paró la tarea.

| Candidatas | Regiones | P | R | F1 | F-beta (β = 2) | Recall obj. | Precisión obj. |
|---|---|---|---|---|---|---|---|
| 0,50 | 0,30 | 0,665 | 0,867 | 0,753 | 0,818 | 0,907 | 0,751 |
| 0,50 | 0,25 | 0,657 | 0,870 | 0,749 | 0,817 | 0,914 | 0,719 |
| 0,50 | 0,20 | 0,648 | 0,873 | 0,744 | 0,816 | 0,920 | 0,684 |
| 0,50 | 0,15 | 0,637 | 0,874 | 0,737 | 0,814 | 0,924 | 0,644 |
| 0,50 | 0,10 | 0,624 | 0,875 | 0,728 | 0,810 | 0,927 | 0,601 |
| 0,45 | 0,30 | 0,635 | 0,881 | 0,738 | 0,818 | 0,906 | 0,716 |
| 0,45 | 0,25 | 0,626 | 0,887 | 0,734 | 0,819 | 0,922 | 0,680 |
| 0,45 | 0,20 | 0,616 | 0,891 | 0,728 | 0,818 | 0,932 | 0,643 |
| 0,45 | 0,15 | 0,604 | 0,894 | 0,721 | 0,816 | 0,939 | 0,600 |
| 0,45 | 0,10 | 0,589 | 0,895 | 0,710 | 0,811 | 0,944 | 0,552 |
| 0,40 | 0,30 | 0,606 | 0,885 | 0,719 | 0,810 | 0,892 | 0,681 |
| 0,40 | 0,25 | 0,597 | 0,897 | 0,717 | 0,815 | 0,915 | 0,649 |
| **0,40** | **0,20** | **0,585** | **0,903** | 0,710 | 0,814 | 0,931 | 0,608 |
| 0,40 | 0,15 | 0,572 | 0,909 | 0,702 | 0,813 | 0,946 | 0,561 |
| 0,40 | 0,10 | 0,554 | 0,912 | 0,690 | 0,808 | 0,955 | 0,503 |
| 0,35 | 0,30 | 0,574 | 0,873 | 0,692 | 0,790 | 0,843 | 0,642 |
| 0,35 | 0,25 | 0,564 | 0,891 | 0,691 | 0,798 | 0,881 | 0,608 |

**Lectura:** con buena luz, aflojar los filtros cuesta poco. El F-beta apenas se mueve (0,818 → 0,814) y la
precisión baja de forma gradual. Es el compromiso que pedía el profesor.

### 1.8 Versión 3: punto de trabajo permisivo (preparada el 6 dic, sin ejecutar)
- **Qué se cambia:** solo los dos umbrales que deciden qué pasa, el de candidatas y el de aceptación de regiones. El modelo, la morfología y el refinado son los de la v2.
- **Regla, fijada antes de ejecutar:** entre los puntos con **recall ≥ 0,90 en el k-fold**, el de mayor precisión. Requisito de la aplicación: el robot debe encontrar al menos 9 de cada 10 píxeles de manzana con buena luz.
- **Resultado esperado:** si la ejecución reproduce la v2, la regla elegirá candidatas 0,40 y regiones 0,20.
- **Declaración obligatoria:** ese punto es también el mejor del barrido sobre el test (1.6). La regla se fijó después de ver los dos barridos, así que hay que contarlo tal cual. La cifra de la v3 en el test es orientativa, no imparcial.
- **En el notebook:** celda nueva antes de la sección 10, con la constante `RECALL_MIN`. Genera la figura `10_puntos_de_trabajo.png` y la tabla `resultados/tabla_test_versiones.md` (v1, v2 y v3).

---

## 2. Dónde nos equivocamos y qué aprendimos

| # | Error o fallo | Cómo lo vimos | Qué aprendimos o cómo se corrige |
|---|---|---|---|
| 1 | La v1 se ajustó con F1 y quedó demasiado estricta | Recall 0,008 en las imágenes 166–179 | El k-fold solo mide la generalización dentro de los datos que hay. Sin imágenes oscuras en el conjunto inicial, no podía avisar. El punto de trabajo es una decisión de requisitos, no solo de métrica |
| 2 | Pensar que el problema eran los filtros | Diagnóstico por etapas (1.5) | El límite real es la Etapa A con poca luz. **Medir etapa por etapa antes de tocar nada** |
| 3 | La v2 y la v3 se decidieron después de ver el test | Es inevitable una vez visto | Declararlo en el notebook, el README y la memoria. La cifra limpia es la de la v1. Para medir la v3 de verdad haría falta un conjunto nuevo |
| 4 | El barrido de viabilidad se hizo sobre el test | Lo hicimos para saber si el 0,4 era posible | Útil (sabemos que no se llega aflojando solo los filtros), pero es mirar el test. Va declarado como descriptivo. La v3 coincide con el mejor punto de ese barrido y hay que decirlo |
| 5 | El refinado de la Etapa B no hace nada en la v2 | Métricas idénticas con y sin refinado (F1 0,753) | Decirlo en la memoria. Es un paso que se podría quitar |
| 6 | Las importancias de la Etapa B son casi planas | Máximo 0,005, cuando el reparto uniforme sería 0,0033 (304 descriptores), en la v1 y en la v2 | No sacar conclusiones del ranking en la defensa |
| 7 | La Etapa B quita detecciones buenas con poca luz | En 166–179, la Etapa A sola (F1 0,223) supera al sistema completo (0,178) | Va en Limitaciones. La Etapa B es un filtro de precisión, aprendido solo con buena luz |
| 8 | La documentación se quedó desfasada | Al revisar el 6 dic | El README decía 3 h 40 min (ahora unos 80); la declaración de IA dice «test sin ajustes»; las figuras de la memoria son copias de la v1. Corregirlo todo antes de la entrega |
| 9 | Afirmaciones sin comprobar durante el trabajo | Se dijo que las figuras no se habían regenerado y sí lo estaban, en `resultados/figuras/` | Comprobar en disco antes de dar algo por hecho |
| 10 | Estimar mal el tiempo de ejecución | Se esperaban 3 h 40 min y fueron 80 min | El coste depende del modelo que elija Optuna. Dar rangos, no una cifra fija |

## 3. Aprendizajes técnicos para contar
- **Precisión frente a recall:** el mismo sistema puede ser estricto (v1) o permisivo (v3) solo con los umbrales. La figura del k-fold con los tres puntos lo enseña de un vistazo.
- **Los métodos basados en color no resisten el contraluz:** sin información de color, ningún umbral recupera la manzana. La solución de fondo es normalizar la iluminación (CLAHE o estiramiento sobre L, cromaticidad normalizada) y entrenar con copias oscurecidas, validando en k-fold. Queda como trabajo futuro.
- **La Etapa B como filtro de precisión:** en el k-fold de la v2, la precisión por objeto sube de 0,522 (todas las candidatas) a 0,751, pero el filtro solo sabe lo que vio con buena luz.
- **SVM RBF frente a Random Forest:** con F-beta gana la SVM, que además predice más rápido (unos 4 µs por píxel frente a 16 en el experimento 2) y hace la ejecución mucho más corta.
- **Protocolo:** k-fold por bloques de imágenes consecutivas, para no inflar las métricas con fotogramas casi iguales, y test una sola vez. Cuando se rompe, se declara.

## 4. Guion de la historia (memoria y defensa de 10 minutos)
1. **Problema y datos** (1 min): manzanas del árbol de delante, 100 imágenes iniciales y 30 de test, solo temas 2–7.
2. **Protocolo** (1 min): k-fold por bloques, test una vez, por qué no se usa la exactitud.
3. **Pipeline** (2 min): preprocesado, Etapa A, Etapa B; experimentos 1–3.
4. **v1 en el test** (1 min): bien en 150–165 y fallo en 166–179. Es la cifra imparcial.
5. **Diagnóstico** (1 min): la tabla por etapas; el límite está en la Etapa A con poca luz.
6. **v2 y v3** (2 min): la indicación del profesor, las reglas sin traje y la figura de los puntos de trabajo. El resultado se declara como posterior al test.
7. **Errores, limitaciones y trabajo futuro** (1,5 min): tabla de la sección 2 y robustez a la iluminación.
8. **Conclusiones** (0,5 min).
