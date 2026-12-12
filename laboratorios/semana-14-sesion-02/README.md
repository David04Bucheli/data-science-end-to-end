# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

_(tu respuesta)_

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

_(tu respuesta)_

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

«El bosque aleatorio acierta con un RMSE de 2.93 sobre la prueba por fecha, contra 3.83 de la línea base de la mediana, y su costo de negocio en la validación temporal es de 2.29.»

«El modelo le dice a cada tienda cuánto pedir de cada producto, para que falten y sobren menos unidades, y por ahora funciona dentro de lo esperado.»

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Le diría el porcentaje de pasajeros que pagó más de lo estimado: en la semana del 16 de noviembre, 47% de los pasajeros pagó más de 20% sobre la tarifa que le estimó la app (en las dos semanas anteriores fue 3% y 6%). Si prefiere dólares, la diferencia promedio: 4.23 dólares más por viaje. Los dos son números de pasajeros y de plata, sin MAE.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

Lo que cambia entre uno y otro:

- La métrica: MAE en dólares (el técnico) contra el porcentaje de pasajeros que pagó más de 20% sobre lo estimado (el ejecutivo).
- La cantidad de series: dos (taxímetro y tarifa fija) contra una sola.
- El tipo de barras: agrupadas por semana contra una barra por semana.
- El título: describe qué se mide («MAE de la tarifa estimada por semana y tipo de tarifa») contra una conclusión («Desde el 16 de noviembre, casi la mitad de los pasajeros paga bastante más de lo que le estimamos»).
- Los colores: azul y naranja para distinguir las series, sin significado, contra gris para las semanas normales y rojo para las dos últimas.
- La referencia y la leyenda: línea punteada con el MAE de prueba (1.17) y leyenda, contra ninguna de las dos.
- Los valores: se leen en el eje contra el número escrito encima de cada barra (3%, 6%, 47%, 46%).
- Los ejes: «MAE (dólares)» contra «Pasajeros que pagaron más de 20% sobre lo estimado (%)», y sin los bordes superior y derecho.
- Lo que muestran: el técnico dice dónde está el error (taxímetro sube de 1.30 y 1.41 a 4.75 y 4.62; tarifa fija queda en 0.2 a 0.4); el ejecutivo dice solo que algo pasó el 16.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

Desde la semana del 16 de noviembre el MAE de la versión 1 se multiplica por 3.7, y el error está en los viajes por taxímetro.

Se midió el MAE semanal de la tarifa estimada contra la cobrada en 1156 viajes de noviembre: 1.18 y 1.34 en las dos primeras semanas y 4.29 y 4.30 en las dos últimas, contra 1.17 en prueba.
En taxímetro pasa de 1.30 y 1.41 a 4.75 y 4.62; en tarifa fija se queda entre 0.2 y 0.4.
Se concluye deriva conceptual: con los mismos viajes, la tarifa cobrada subió unos 4.2 dólares por viaje. Hay que reentrenar con datos posteriores al 16.
Limitación: son solo cuatro semanas y no sabemos la causa del cambio.

**Diapositiva ejecutiva** (para la gerente de operaciones):

Desde el 16 de noviembre, casi la mitad de los pasajeros paga más de lo que la app les estimó, y hay que actualizar el modelo.

Qué pasó: desde el 16 de noviembre, 47% de los pasajeros pagó más de 20% sobre lo estimado; antes eran entre 3% y 6%.
Qué cuesta: en promedio, 4.2 dólares más por viaje de lo que la app prometió. Los viajes con tarifa fija al aeropuerto no se afectan.
Qué recomendamos: reentrenar el modelo con las tarifas nuevas de noviembre.
Qué necesitamos de usted: confirmar si hubo un cambio de tarifas el 16 de noviembre y aprobar el reentrenamiento.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

El paso 4 me dio: «La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal.» Dice cuánto costó, pero no qué pasó (el modelo dejó de detectar fraudes: el recall bajó de 0.74 a 0.28), ni cuánto costaría seguir así (5968 dólares más que un mes normal), ni qué recomendamos, ni qué necesitamos de la gerente. Una cifra sin decisión asociada no le sirve para decidir nada.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

Desde la semana del 16 de noviembre, el sistema de fraude detecta 28 de cada 100 fraudes, cuando antes detectaba unos 75. Esa semana el fraude que no detectamos y las revisiones costaron 2359 dólares, 2.7 veces una semana normal (867), y un mes así costaría unos 5970 dólares más que uno normal. Recomendamos reentrenar el modelo con los pagos de noviembre. Necesitamos su aprobación para hacerlo y que nos confirme cuánto cuesta en realidad un fraude no detectado. Mientras no se reentrene, seguiremos perdiendo cerca de 1500 dólares por semana por encima de lo normal.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Lo diría en los dos, con distinto detalle. En el ejecutivo, en una frase («calculado con 40 dólares por fraude no detectado, una estimación»): toda la cifra en dólares depende de él y la gerente es quien puede corregirlo. En el técnico, con su origen (una suposición de la Semana 11) y cómo cambia el resultado.

Si el costo real fuera la mitad (20 dólares), la semana del 16 costaría 1259 en vez de 2359, una semana normal 507 en vez de 867 (2.5 veces en lugar de 2.7), y un mes así 3008 dólares más en vez de 5968. La recomendación de reentrenar se mantiene, porque el costo sigue siendo 2.5 veces el normal; lo que cambia es cuánto vale la pena invertir en arreglarlo.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Las unidades que faltan por cada 1,000 productos-tienda-día: 659 con el modelo, 748 con el promedio de cada producto y 1,315 sin predicción. No aparece en la técnica, que usa el RMSE y el costo de negocio. Salió de `python -m monitoreo.error_por_grupo`: en toda la prueba por fecha (39,962 ventas), el promedio de unidades que faltan por venta (0.659, 0.748 y 1.315), multiplicado por 1,000. También son nuevos en la ejecutiva el 30% y el 50% sobre lo normal, que salen del costo semanal de `docs/criterio_retirada.md` (3.40 y 3.90 contra un promedio de 2.60).

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Que las ventas no son la demanda: si un producto se agota, las ventas se cortan y no sabemos cuánto más se habría vendido, así que las faltas que medimos son un mínimo. En la técnica: «`UNITS` son ventas, no demanda: con faltantes las ventas se cortan y el error se subestima». En la ejecutiva, sin el nombre de la columna: «Las unidades que faltan son más que las que contamos: si un producto se agotó, no sabemos cuánto más se habría vendido», y lo que hace falta para corregirlo, registrar los días en que un producto se agota, entre lo que necesitamos. El supuesto del costo de 3 a 1 también está en las dos: en la técnica como «un supuesto de esa semana», y en la ejecutiva como lo primero que necesitamos que inventario confirme.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Apagaría el modelo si su costo de negocio semanal (faltante 3, sobrante 1) superara 3.90, lo que cuesta no pedir nada, durante dos semanas seguidas, o si superara 3.40 (el promedio más tres desviaciones de las semanas de la prueba) y siguiera así cuatro semanas después de reentrenarlo. Con 2.86 (1.25 veces el de la validación) solo revisaría: en las 55 semanas de la prueba lo superó diez veces y el modelo estaba bien. Tendrían que enterarse el equipo de inventario de cada tienda, que usa la tabla nocturna para pedir, quien administra el proceso por lotes y quien aprueba el presupuesto de inventario. Mientras tanto, las tiendas pedirían con el promedio de ventas de cada producto, que cuesta 5% más de errar que el modelo.
