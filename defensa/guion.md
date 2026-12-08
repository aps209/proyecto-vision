# Guion de la defensa (10 minutos)

Diapositivas en `defensa.pdf` (fuente: `defensa.tex`, se compila con `tectonic defensa.tex`).
Usa la fuente Avenir Next de macOS. Las figuras salen de `../memoria/figuras/` y las fotos de `img/`.

La historia tiene cuatro partes, marcadas en la barra de arriba: **el problema**, **lo que hemos hecho**
(versión 1, 2 y 3, cada una frente a la anterior), **el sistema final** y **las conclusiones**.

| # | Diapositiva | Tiempo | Qué decir |
|---|---|---|---|
| 1 | Portada | 0:10 | Título y nombre. |
| 2 | El problema | 0:50 | Un robot fotografía un manzano y hay que devolver una máscara con sus manzanas. Solo las del árbol de delante: señalar la imagen 92, con manzanas amarillas al fondo que no están en la máscara. Restricción: técnicas clásicas de los temas 2 a 7. |
| 3 | Cómo medimos | 0:50 | Las imágenes son fotogramas seguidos, por eso k-fold por bloques. F1 y no exactitud, porque la manzana es el 4 % de los píxeles. El test tiene dos caras: una plantación parecida a la nuestra y otra a contraluz. Esa diferencia es la que va a mover toda la historia. |
| 4 | Versión 1: el sistema | 0:50 | Un umbral se queda en F1 0,60 y pierde la mitad de la manzana. Por eso dos etapas: la A decide píxel a píxel, la B mira regiones enteras y descarta las del fondo. Random Forest en las dos, ajustado con Optuna, k-fold y F1. |
| 5 | Versión 1: resultado | 0:50 | Con buena luz va muy bien: 0,735 en el test, coherente con el 0,772 del k-fold, y si marca algo acierta (0,899). Frente al umbral gana 13 puntos con buena luz. Pero a contraluz casi no detecta nada: 0,016. Es la única cifra de test limpia. |
| 6 | Versión 2 | 0:50 | Decidimos que el sistema era demasiado estricto. Cambiamos el criterio a F-beta con beta 2 y la máscara de cielo y tierra; Optuna elige una SVM RBF. Ganamos: recall del k-fold de 0,75 a 0,87 y contraluz de 0,016 a 0,178. Perdemos: precisión, y bajamos con buena luz de 0,735 a 0,669. Decir que se decidió después de ver el test. |
| 7 | Diagnóstico | 0:50 | ¿Por qué tan poco? Medimos cuánta manzana sobrevive a cada paso. Con buena luz sobrevive casi toda; a contraluz se pierde en la Etapa A: la probabilidad mediana cae de 0,82 a 0,21, porque el brillo de la manzana es 45 sobre 255. Los filtros de después solo pueden recuperar una parte. |
| 8 | Versión 3 | 0:50 | Con lo que dice el diagnóstico, solo podemos aflojar los filtros. Regla fijada antes de ejecutar: encontrar al menos el 90 % de la manzana en el k-fold y, con eso, el punto más preciso. Ganamos: contraluz de 0,178 a 0,286. Perdemos: precisión, y con buena luz bajamos a 0,624 y la precisión por objeto a 0,43. Decir que miramos un barrido sobre el test antes de fijar la regla. |
| 9 | Las tres versiones | 0:50 | Izquierda: cada versión se mueve hacia más recall y menos precisión. Derecha: con buena luz baja un poco en cada paso; a contraluz sube; en las 30 imágenes, casi empate. Leer la frase de abajo. |
| 10 | En imágenes | 0:30 | En la 152, las versiones 2 y 3 marcan manzanas amarillas del fondo (rojo). En la 172, la 3 acierta algunas más, pero la mayoría sigue en azul. |
| 11 | Sistema final | 0:50 | Elegimos la versión 3: es la única que detecta algo a contraluz, encuentra el 90 % de la manzana en el k-fold y es la mejor en las 30 de test. Lo que cuesta: más falsas alarmas con buena luz. Si importara más no equivocarse, la elegida sería la versión 1, que además es la única cifra de test limpia. |
| 12 | Conclusiones | 0:40 | Los cuatro puntos, y qué haríamos ahora: normalizar la iluminación, características que no dependan del brillo y entrenar con copias oscurecidas, validado con el k-fold. |
| 13 | Gracias | — | Preguntas. |

Total: unos 9 minutos, con 1 minuto de margen para preguntas o tropiezos. Si va justo, se puede acortar la 3 o la 10.

## Preguntas que pueden salir
- **¿Por qué no usasteis redes neuronales?** El enunciado lo prohíbe. Además, con 100 imágenes el enfoque clásico es razonable.
- **¿Por qué F-beta con beta 2?** Para que encontrar manzana pese el doble que no equivocarse. Es una decisión sobre lo que necesita el robot: si no ve una manzana pierde la fruta; una falsa alarma solo le cuesta un intento.
- **¿La cifra de la versión 3 es fiable?** No como estimación limpia. La regla se fijó después de ver un barrido sobre el test, y el punto elegido coincide con el mejor de ese barrido. La limpia es la de la versión 1.
- **¿Qué mapa usa la Etapa B?** El mapa de probabilidad de la Etapa A. En las 100 imágenes iniciales es *out-of-fold* (lo predice un modelo entrenado con los otros nueve bloques) y en el test lo predice el modelo final. Así la Etapa B aprende con los errores reales de la Etapa A.
- **¿Por qué la Etapa A sola saca más F1 que el sistema completo con buena luz en la versión 3?** Porque la Etapa B se diseñó como filtro de precisión y con umbrales permisivos la usamos para lo contrario. Además, la comparación no está al mismo punto de trabajo.
- **¿Qué aporta el refinado del contorno?** Nada medible en las versiones 1 y 2. Sigue en el código.
- **¿Y los resultados de entrenamiento?** Solo hay una cifra, la del umbral fijo (0,664). Las decisiones se tomaron siempre con validación; la tabla completa está en la memoria (sección 12).
