# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

_(tu respuesta)_

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No alcanza. «Obsoleto» o «deja de cumplir una norma» no traen números: un lunes cualquiera necesito saber qué medir, con qué umbral, durante cuántas semanas, a quién perjudica y quién decide. En la tarifa, ninguna de las dos condiciones aplicaba (el modelo no estaba obsoleto por fecha ni violaba una norma) y aun así 47% de los pasajeros pagaba de más. Hace falta un criterio escrito antes de que pase algo, con métrica, umbral, períodos seguidos, responsable y respuesta (revisar, ajustar o retirar).

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

Cambió. Antes dije solo «si el error sube mucho». Hoy: apagaría el modelo de ventas si su costo de negocio semanal superara 3.90 (más de lo que cuesta no usarlo) durante dos semanas seguidas, o si superara 3.40 y siguiera así cuatro semanas después de reentrenarlo; con un costo sobre 2.86 solo reviso, y sobre 3.40 dos semanas seguidas lo reentreno. Y revisaría aparte un grupo, por ejemplo una tienda o los alimentos en días SNAP, donde el error sea mucho mayor que el total, con un mínimo de casos, aunque el total se vea bien. Retirar lo decide quien aprueba el presupuesto de inventario con el autor del proyecto; se entera el equipo de inventario de cada tienda, que pasaría a pedir con el promedio de ventas de cada producto.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Esperaría a la semana siguiente. El criterio, escrito antes de ver noviembre, pide dos semanas seguidas con más de 25% de pasajeros perjudicados para apagar; con el 47% de la semana del 16 el script dice solo `ajustar`, y `retirar` llega el 23 (46%). Si apago esa misma semana, evito que otra semana de unos 300 viajes pague unos 4.2 dólares de más por viaje, pero apago por una sola semana que podía ser un accidente (un feriado, un evento) y los pasajeros pierden la estimación. Si espero, pierdo una semana más de tarifas que quedan cortas, pero tengo la certeza de que el cambio no se corrigió solo. Lo razonable es ajustar (reentrenar) desde esa misma semana y apagar solo si la segunda semana lo confirma.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No, no vale igual para todas. Esperaba que estuviera peor una zona sin viajes de tarifa fija y con pocos viajes, como Harlem. El script la marca: antes del 16, 10.3% de sus pasajeros (39 viajes) pagaba más de 20% sobre lo estimado, más del doble del 4.4% del total. También tenía uno de los MAE más altos (1.76, contra 1.17 en prueba). JFK, en cambio, estaba en 0%, porque su tarifa es fija. El total escondía a este grupo.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

El día que dice `retirar`, hay que apagar el modelo (el servicio deja de estimar) y poner en su lugar lo que lo reemplaza: que la app muestre solo la tarifa que va a fijar el taxímetro, sin estimación del modelo. También hay que avisar a operaciones y a quien dirige la app, abrir el reentrenamiento y escribir qué tiene que cumplir la versión nueva para volver (por ejemplo, un MAE por debajo de 1.75 en las últimas semanas y ninguna zona perjudicada). El pasajero ya no ve una tarifa exacta estimada, sino un rango o el aviso de que la tarifa final la fija el taxímetro; los viajes con tarifa fija al aeropuerto siguen igual, porque su precio no depende del modelo.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

La semana del 23 de noviembre dice `esperar`. El script no la juzga porque no es madura: su domingo (29 de noviembre) más 21 días es el 20 de diciembre, y hoy es 14, así que todavía faltan fraudes por confirmarse (hay 66; al terminar son 82). Su recall ya está calculado (0.394), pero es provisional: con la decisión que saldría con datos incompletos, `ajustar`, y con un costo de 1717 apenas bajo el umbral de daño de 1734 (2 veces 867), podría ser una falsa tranquilidad.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Salió `extranjera`: 244 pagos legítimos antes del 16 de noviembre. De cada 100 compras legítimas con tarjeta extranjera, el sistema manda a revisión unas 10 (9.8); de las nacionales, unas 3 (2.9), y en el total, 3.5.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Ni ajustar ni retirar: el criterio dice revisar, y eso hago, sin apagar el modelo. Funciona bien (recall de 0.73 en extranjeras y 0.75 en nacionales antes del cambio), pero molesta a tres veces más compras legítimas de ese grupo. El fraude es un poco más frecuente en tarjetas extranjeras (5.8% contra 4.8%), pero eso no explica que se revise 13.5% de sus pagos contra 6.3% en nacionales. Tendría que decidirlo quien responde por el fraude y por los clientes (el área de riesgo, con servicio al cliente y cumplimiento), no solo el equipo de datos. Necesitan saber: la tasa de revisión por origen, cuántos clientes afectados hay, qué cuesta cada revisión para el cliente, si puede reclamar y cuánto subiría el fraude no detectado si se baja el umbral para ese grupo.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Con `HOY = "2026-12-21"`, la semana del 23 deja de ser provisional: se confirman los fraudes que faltaban (de 66 a 82), su recall pasa a 0.402 y su costo de 1717 a 2056, que supera el umbral de daño de 1734. Junto con la semana del 16 (2359) son dos semanas seguidas con daño, y la decisión cambia de `esperar` a `retirar`. La espera de una semana cambió la decisión porque con los datos de hoy no se podía ver todo el daño; esperar evitó decidir con datos incompletos.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

No tengo semanas reales de producción en el repositorio (`monitoreo/predicciones.jsonl` no se sube), así que lo probé con las 55 semanas completas de la prueba por fecha, como si fueran producción (`python -m monitoreo.error_por_grupo`). Se cumple la condición 1, revisar: el costo semanal superó 2.86 en 10 de las 55 semanas, y en dos semanas seguidas dos veces (febrero y mayo de 2016). No se cumplieron ajustar (3.40: el máximo fue 3.35), retirar (3.90), la alerta de deriva (el PSI más alto fue 0.034, bajo 0.10) ni las condiciones por grupo: los alimentos en días SNAP llegaron a 1.23 unidades faltantes por venta en un período (el umbral es 1.25) y CA_4 pasó 1.25 en un período (1.32), pero ninguno dos períodos seguidos. Mi primera versión del criterio apagaba el modelo con 2.86 dos semanas seguidas, y eso se habría cumplido en febrero con el modelo sano: por eso quedó en revisar, y subí a 3.40 para ajustar y a 3.90 para retirar.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

Los alimentos en días SNAP: es donde más unidades faltan por venta (0.92, contra 0.77 en los alimentos de otros días y 0.64 en total), y el beneficio SNAP solo se gasta en alimentos, así que la falta le cae a una familia que compra con ese beneficio, tiene menos margen para ir a otra tienda y no tiene a quién reclamarle. No es que el modelo falle más con ellos: por unidad vendida falla casi igual (0.48 contra 0.45); pesan porque ahí la falta se paga distinto. En pesos, los alimentos (`FOODS_3` solo) son el 41% del costo con 27% de las ventas, pero eso es porque se venden más. Por eso no elegí una tienda: `CA_3` cuesta 3.87 contra 2.56 de la cadena, pero por unidad vendida es la mejor (1.83 contra 1.99); solo vende más. Y la venta lenta (`HOBBIES_2`, `HOUSEHOLD_2`) es donde el modelo más falla en proporción (3.22 y 2.73 por unidad vendida), pero pesa 2% y 7% del costo y no le cae a nadie en particular.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
