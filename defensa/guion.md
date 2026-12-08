# Guion de la defensa (10 minutos)

Diapositivas en `defensa.pdf` (fuente: `defensa.tex`, se compila con `tectonic defensa.tex`).
Las figuras salen de `../memoria/figuras/`.

| # | Diapositiva | Tiempo | Qué decir |
|---|---|---|---|
| 1 | Portada | 0:10 | Título y nombre. |
| 2 | El problema | 1:00 | Un robot fotografía un manzano y hay que devolver una máscara con sus manzanas. Solo las del árbol de delante: las del fondo y las del suelo no cuentan (señalar la imagen 92, con manzanas amarillas al fondo que no están en la máscara). Restricción: temas 2 a 7, sin redes ni scikit-learn. |
| 3 | Cómo medimos | 1:00 | Las imágenes son fotogramas seguidos, por eso k-fold por bloques de 10. Optuna elige parámetros con esa media. La exactitud no vale porque la manzana es el 4 % de los píxeles. Avisar ya de que el test se usó una vez con la versión 1 y que las versiones 2 y 3 se decidieron después de verlo. |
| 4 | Primer intento | 0:45 | Probamos lo más sencillo. Ningún canal pasa de 0,68 y el mejor método sin aprendizaje da 0,60 con recall 0,50. Con solo color, una manzana del fondo y una de delante son iguales. De ahí la propuesta. |
| 5 | La propuesta | 0:50 | Dos etapas. A decide píxel a píxel con 38 características. B mira regiones completas con 304 descriptores y descarta sobre todo las del fondo. Todo con OpenCV o NumPy. |
| 6 | Versión 1 | 1:05 | Resultado limpio: 0,772 en k-fold, 0,735 en imágenes parecidas, 0,016 en la plantación nueva. Enseñar la imagen 172: casi todo en azul. El k-fold no podía avisar porque no hay imágenes así en los datos. |
| 7 | Diagnóstico | 1:00 | Antes de tocar nada, medimos etapa por etapa. Las manzanas a contraluz tienen brillo 45 frente a 150–200, y la Etapa A les da probabilidad 0,21 frente a 0,82. Los filtros no son la causa. |
| 8 | Dos cambios | 1:15 | Versión 2: F-beta con beta 2 y SVM RBF. Versión 3: mover dos umbrales con una regla fijada en el k-fold, recall de al menos 0,90. Decir en voz alta que se decidieron después de ver el test y que el punto elegido coincide con el mejor del barrido sobre el test. |
| 9 | Comparación | 1:00 | A contraluz pasamos de 0,016 a 0,286. Con buena luz, de 0,735 a 0,624 y la precisión por objeto de 0,90 a 0,43. No llegamos al 0,4. |
| 10 | Mismas imágenes | 0:30 | En la 152, las versiones 2 y 3 marcan manzanas amarillas del fondo. En la 172, la 3 acierta más pero la mayoría sigue en azul. |
| 11 | El sistema final | 0:45 | La v3: SVM RBF que da el mapa de probabilidad y dos umbrales (0,40 y 0,20). La elegimos porque es la única que detecta algo con mala luz y cumple el recall del 90 %; lo que cuesta es precisión. Recordar que su cifra de test es orientativa y que la limpia es la de la v1. Si preguntan por entrenamiento: solo hay una cifra, la del umbral fijo; el resto se midió en validación y test (tabla completa en la memoria, sección 12). |
| 12 | Conclusiones | 0:40 | Qué funcionó, qué no, y qué haríamos: normalizar la iluminación y entrenar con copias oscurecidas, validado con el k-fold. |

Total: unos 10 minutos. Si va justo, se puede acortar la diapositiva 4 o la 10.

Los mapas: el que ve la Etapa B es siempre el mapa de probabilidad de la Etapa A. Para las 100 imágenes iniciales es *out-of-fold* (lo predice un modelo entrenado con los otros nueve bloques) y para el test lo predice el modelo final. Está explicado en la sección 7.5 de la memoria.

## Preguntas que pueden salir
- **¿Por qué no usasteis redes neuronales?** El enunciado lo prohíbe. Además, con 100 imágenes el enfoque clásico es razonable.
- **¿Por qué F-beta con beta 2?** Para que encontrar manzana pese el doble que no equivocarse. Es una decisión sobre lo que necesita el robot.
- **¿La cifra de la versión 3 es fiable?** No como estimación limpia. La regla se fijó después de ver un barrido sobre el test, y el punto elegido coincide con el mejor de ese barrido. La limpia es la de la versión 1.
- **¿Por qué la Etapa A sola saca más F1 que el sistema completo con buena luz en la versión 3?** Porque la Etapa B se diseñó como filtro de precisión y con umbrales permisivos la usamos para lo contrario. Además, la comparación no está al mismo punto de trabajo.
- **¿Qué aporta el refinado del contorno?** Nada medible en las versiones 1 y 2. Sigue en el código.
