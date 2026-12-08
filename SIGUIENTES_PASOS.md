# Siguientes pasos (actualizado el 6 dic 2026, noche)

La historia completa y el porqué de cada decisión están en [BITACORA.md](BITACORA.md).

**Fechas:** entrega de la memoria y el código el **9 dic** y defensa (10 minutos) el **15 dic**.

---

## 1. Mañana: «ejecuta todo»

```bash
./ejecutar_todo.sh
```

**Qué hace:**
- Ejecuta el notebook completo con `caffeinate`, así que el Mac no se suspende.
- Guarda la salida en `ejecucion_AAAAMMDD_HHMM.log`.
- Dura alrededor de **1 h 40 min**: unos 80 min de la v2 más unos 15–20 min de la rejilla de la v3.
- Deja el Mac enchufado y con la tapa abierta.

**Qué incluye el notebook** (preparado el 6 dic, sin ejecutar):
- Todo lo de la v2: F-beta con β = 2, máscara al 0,1 %, Optuna en las etapas A y B.
- **Celda nueva, «Versión 3: punto de trabajo más permisivo»** (antes de la sección 10):
  - Baja los umbrales de candidatas (de 0,5 a 0,30) y de regiones (de 0,3 a 0,10) en pasos de 0,05 y evalúa cada punto con el k-fold.
  - Elige el de mayor precisión entre los que tienen recall ≥ `RECALL_MIN = 0.90`.
  - Reentrena el modelo de regiones con las 100 imágenes y lo guarda (`config_regiones.json`, `modelo_regiones.yml.gz`).
  - Genera la figura `resultados/figuras/10_puntos_de_trabajo.png`: precisión frente a recall, con la v1, la v2 y la v3.
- **Sección 11 (test):** la tabla compara la v1, la v2 y la v3 y se guarda en `resultados/tabla_test_versiones.md`.

**Ya está preparado:**
- [x] Resultados de la v2 copiados en `resultados/v2_fbeta/`. Los usa la tabla comparativa y el script se niega a arrancar si faltan.
- [x] Copia del notebook ejecutado de la v2 en `resultados/v2_fbeta/proyecto_manzanas_v2_ejecutado.ipynb` (no va a git).
- [x] El notebook pasa la validación de nbformat y la sintaxis de todas las celdas. La lógica de selección está probada con las cifras del k-fold.
- [x] Los logs de ejecución están en `.gitignore`.

**Decide antes de ejecutar (si no dices nada, se queda como está):**
- `RECALL_MIN = 0.90`.
  - Con 0,88 saldría candidatas 0,45 y regiones 0,30 (P 0,635), y con 0,89, candidatas 0,45 y regiones 0,20 (P 0,616): sistemas menos permisivos.
  - Con 0,91 saldría candidatas 0,40 y regiones 0,10 (P 0,554).
  - Cifras del barrido del k-fold del 6 dic (BITACORA 1.7). Faltan los puntos con candidatas 0,35 (regiones por debajo de 0,25) y 0,30, que la ejecución sí medirá.
- Hacer commit del estado actual (v2 ejecutada) antes de lanzar, para tenerlo en git. Te lo recomiendo.

**Comprobar al terminar:**
- [ ] Que el log acaba con `exit=0` y ninguna celda tiene error.
- [ ] El punto elegido por la v3 y la tabla del k-fold v1/v2/v3 (salida de la celda de la v3).
- [ ] `resultados/tabla_test_versiones.md`: el F1 en 166–179 y en 150–165. Por el barrido de viabilidad se espera unos 0,3–0,35 en 166–179, a costa de bajar en 150–165. El objetivo de 0,4 del profesor no se alcanza aflojando solo los filtros.
- [ ] Que Optuna ha repetido lo de la v2 (SVM RBF, candidatas 0,5, regiones 0,3). Si no, la v2 de referencia sigue siendo la de `resultados/v2_fbeta/`.

## 2. Después de la ejecución (7–8 dic)
- [ ] **Memoria (`memoria/memoria.tex`):**
  - [ ] Completar el comentario `% PENDIENTE` de la sección «Desarrollo después del test» con la regla, los umbrales, el k-fold, el test de la v3 y la declaración de que coincide con el mejor punto del barrido sobre el test.
  - [ ] Secciones antiguas que siguen con la v1:
    - Etapa A: ahora gana la SVM RBF, no el Random Forest.
    - Máscara de cielo y tierra: umbrales nuevos.
    - Sistema final, evaluación sobre el test, limitaciones, conclusiones y reproducción (unos 100 min, no 3 h 40 min).
  - [ ] En «Evaluación sobre el test», la frase de que corregir las imágenes 166–179 sería ajustar con el test choca ahora con la sección nueva. Reformularla.
  - [ ] **Declaración de IA:** dice que el test se usó sin ajustar nada. Añadir los cambios posteriores al test (v2 y v3), el barrido descriptivo y el uso de IA en esta fase.
  - [ ] Figuras: copiar las nuevas de `resultados/figuras/` a `memoria/figuras/` (05, 06, 07, test_152, 160, 172 y la nueva 10) y recompilar el PDF.
- [ ] **README:** cifras v1/v2/v3, duración y sección de la v3 declarada. Ya no dice «aún no se ha ejecutado».
- [ ] **Decisión que falta:** qué versión se presenta como sistema final. Te recomiendo la **v3**, porque es lo que pidió el profesor y lo que produce el código, con la v1 como medida imparcial del test.
- [ ] Revisión final del autor, commit y paquete de entrega: sin `.venv` (832 MB) ni logs; revisar si `resultados/fiftyone` (30 MB) entra.

## 3. Defensa (10–14 dic)
- [ ] 8–10 diapositivas siguiendo el guion de BITACORA, sección 4.
- [ ] Figuras clave: pipeline, diagnóstico por etapas, puntos de trabajo (figura 10), ejemplos del test (152, 160, 172) y tabla de versiones.
- [ ] Ensayar con cronómetro.

## 4. No hacer (salvo que cambie algo)
- Ajustar umbrales mirando el test, o volver a cambiar β por lo que salga en el test.
- La v3 con normalización de iluminación o copias oscurecidas: queda como trabajo futuro en la memoria. Si el profesor insiste en el 0,4, es lo único que podría acercarse, y tendría que validarse en el k-fold con imágenes oscurecidas.
