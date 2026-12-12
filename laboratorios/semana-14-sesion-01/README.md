# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La deriva de datos es un cambio en la distribución de lo que le llega al modelo (sus features), aunque la relación entre esas entradas y lo que se predice siga igual. Ejemplo: en una semana de feriado llegan muchos más viajes al aeropuerto que en una semana normal. La deriva conceptual es un cambio en esa relación: las mismas entradas ahora corresponden a otro resultado. Ejemplo: la ciudad aumenta 20% la tarifa por taxímetro, y el mismo viaje, con la misma distancia y a la misma hora, se cobra más.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque cada una se ve en un lugar distinto y ninguna reemplaza a la otra. El desempeño solo se conoce cuando llega la verdad (la tarifa cobrada), así que avisa tarde; la deriva de datos se mide el mismo día, con solo las entradas, y sirve de alerta temprana. Pero mirar solo las entradas no ve la deriva conceptual (las entradas no cambian y el modelo empeora), y no toda deriva de datos hace daño (la semana de feriado no empeoró el modelo). Con las dos señales y el desempeño se puede distinguir qué pasó y qué hacer.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la relación entre el viaje y su tarifa, no los viajes: con las mismas zonas, distancias y horas, desde el 16 de noviembre la tarifa cobrada es mayor (31.41 de promedio contra 27.18 estimado en la semana del 16). Eso es deriva conceptual: el modelo aprendió una función de las entradas a la tarifa, y esa función cambió.

Mirando solo los viajes que llegan no lo habría detectado: las entradas son las mismas, así que ninguna alerta sobre ellas salta. Se ve comparando lo estimado con lo cobrado (el MAE por semana o el sesgo promedio).

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI pequeño pero no cero, de unas pocas centésimas: con 300 viajes y 10 casillas, el azar solo ya lo mueve. Medí 200 semanas normales: el PSI de distancia promedió 0.0497 y el de zona 0.0354; el 95% de las semanas quedó bajo 0.0923 y 0.0795. El máximo en 200 semanas fue 0.1214 en distancia y 0.1091 en zona: ninguna semana normal pasó de 0.15.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

Semana de feriado: esperaba que el PSI subiera mucho (cambia qué viajes llegan: más distancias largas y más origen en el aeropuerto) y que el MAE no empeorara, y hasta bajara, porque los viajes al aeropuerto tienen tarifa fija y son fáciles de predecir. Semana del aumento: lo contrario, un PSI como el de una semana normal (los viajes son los mismos) y un MAE mucho mayor.

Resultado: feriado con peso 4: PSI de distancia 0.1887, PSI de zona 0.1964 y MAE 0.9694. Aumento de 20%: PSI 0.0767 y 0.0615, y MAE 4.1638, contra 1.17 de prueba. (En la tabla de abajo, los valores del feriado y del aumento son el promedio de 10 semanas del Paso 4.)

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No: el MAE bajó. Con peso 1 es 1.1919 y con peso 8, 0.9440. El PSI sí se disparó (0.5422 en distancia y 0.4193 en zona, contra 0.0510 y 0.0326 con peso 1) porque los viajes que llegan son otros, pero el modelo se equivoca menos con esos viajes: los del aeropuerto tienen tarifa fija y son los más fáciles de estimar. Es una deriva de datos inofensiva: el PSI avisa que cambió lo que llega, no que el modelo empeoró.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría 0.15. Los dos números: con 0.15 hay 0.000 de falsas alarmas en las 200 semanas normales (el PSI máximo de una semana normal fue 0.1214), y detecta 0.975 de las semanas de feriado ×4. Con 0.10 detecta todo (1.000) pero alerta en 4% de las semanas normales; con 0.20 no hay falsas alarmas pero solo detecta 0.715, y con 0.25, 0.320.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% | 0.0456 | 0.0426 | 4.0505 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

Después de la semana normal: 300 viajes en la ventana, PSI de distancia 0.0534 y de zona 0.0546, sin alerta. Después de la de feriado: PSI 0.258 y 0.2211, alerta encendida. Después de la del aumento: PSI 0.0578 y 0.0477, sin alerta.

No me sorprendió ninguna de las que dijo: la de feriado era la esperada, y el aumento no cambia los viajes. Me faltó una alerta en la semana del aumento, que es la que más empeora el modelo (MAE cercano a 4, contra 1.17 en prueba).

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La alerta del MAE semanal de la sesión pasada: compara lo estimado con la tarifa cobrada, y esa semana el error se multiplicó por 3.5 o más. Tarda más porque necesita la verdad: la tarifa cobrada solo existe cuando termina el viaje y el sistema de cobros la anota, y el MAE de una semana solo se puede calcular cuando esos cobros ya están unidos con sus predicciones. El PSI, en cambio, solo necesita las entradas, que ya están en cada petición.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Con las dos alertas:

- PSI sobre el umbral (0.15) y MAE normal (hasta 1.5 veces el de prueba): deriva de datos que no daña. No reentrenar; revisar qué cambió (un feriado, una zona nueva) y seguir vigilando.
- PSI sobre el umbral y MAE alto: deriva de datos que sí daña. Reentrenar con datos recientes que incluyan la distribución nueva.
- PSI normal y MAE alto: deriva conceptual. Las entradas no explican nada; investigar qué cambió en la relación (un aumento de tarifas) y reentrenar con datos posteriores al cambio.
- PSI normal y MAE normal: nada. Mantener.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana con muchos más viajes nocturnos, o con muchos pagos en efectivo: el monitor solo mira `distancia_km` y `zona_origen` y no la vería. Lo probé con 30 semanas simuladas por caso (peso 8 para esos viajes): con viajes nocturnos el PSI promedió 0.0682 y 0.0339 (máximos 0.138 y 0.0933), y con pagos en efectivo 0.0626 y 0.0488, todo bajo 0.15, y el MAE casi no cambió (1.2249 y 1.1942, contra 1.1846 en semanas normales). No empeoraría: la tarifa depende sobre todo de la distancia y del tipo de tarifa. Podría empeorar si esa feature importara, por ejemplo con un recargo nocturno nuevo, pero eso sería deriva conceptual.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

La deriva de datos más probable en mi proyecto es un cambio en los precios (el precio de lista de muchos productos sube a la vez, o llegan precios vacíos) y la llegada de productos o tiendas nuevos. Los precios desplazados empeorarían poco el modelo si siguen dentro del rango que vio, pero los productos nuevos sí lo empeoran: el codificador del producto no los conoce y el modelo da una estimación genérica, sin ningún error.

La deriva conceptual más probable es que cambie cuánto se vende con el mismo precio, día y tienda: una promoción, un cambio de hábitos de consumo o de los beneficios SNAP. Esa sí empeoraría el modelo, porque aprendió la relación de unos años anteriores a abril de 2015, y las entradas se verían iguales.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

No reentreno de inmediato. Primero reviso qué feature se movió y por qué: si es un cambio real del negocio (una promoción, una temporada) o un problema de datos (precios vacíos). Si es una deriva que no daña, la anoto y sigo vigilando. Como la verdad de mi proyecto llega de 1 a 8 días después, también espero a que cierre esa ventana y vuelvo a mirar el error; si el desempeño sigue igual aunque la deriva persista varias semanas, subo el umbral o actualizo la referencia.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Para un científico de datos: «El bosque aleatorio con `min_samples_leaf=20` tiene un RMSE de 2.93 en la prueba por fecha, contra 3.83 de la línea base de la mediana, y un costo de negocio de 2.29 en la validación temporal.»

Para quien paga: «El modelo le dice a cada tienda cuánto pedir de cada producto para que falten y sobren menos unidades, y por ahora funciona dentro de lo esperado.»
