# Criterio de retirada del modelo de ventas

Cuándo se revisa, se ajusta o se apaga el modelo de `servicio/` y de la tabla nocturna. Los números salen de `python -m monitoreo.error_por_grupo` y de `python -m monitoreo.simular_deriva` (desde `psets/proyecto/`), que tratan la prueba por fecha (de 2015-04-30 en adelante) como si fuera producción: 55 semanas completas; los grupos se miden en 13 períodos de 4 semanas (las primeras 52 semanas). Con el registro real de producción (`monitoreo/predicciones.jsonl` unido con las ventas) cambia la fuente, no las condiciones.

## Qué reemplaza al modelo

Si se apaga, la tabla nocturna se llena con **el promedio de ventas de cada producto**. No es la línea base del PSet 3 (la mediana de `UNITS`): esa vale 0, y pedir cero de todo costaría 3.95 por venta contra 2.61 del modelo (51% más) y dejaría faltar 1.32 unidades por venta contra 0.66; sirve como piso para comparar, no como reemplazo.

Con el promedio por producto, en toda la prueba:

| | RMSE | Costo de negocio (faltante 3, sobrante 1) | Unidades que faltan por venta | Unidades que sobran por venta |
|---|---|---|---|---|
| Modelo | 2.9332 | 2.61 | 0.66 | 0.63 |
| Promedio por producto | 2.9297 | 2.75 | 0.75 | 0.51 |
| Línea base (mediana, siempre 0) | 3.8348 | 3.95 | 1.32 | 0 |

Mientras tanto, el equipo de inventario de cada tienda pierde:

- **Costo de errar, 5% más** (2.75 contra 2.61): faltan 13% más unidades y sobran 19% menos. Lo más caro es el faltante, y es el que empeora.
- **Más en dos tiendas:** CA_3 sube de 3.86 a 4.62 (20%) y CA_1 de 2.80 a 3.06 (9%). En las otras ocho la diferencia es menor de 5%.
- **Todo lo que el modelo sabe y la regla no:** el precio, los días SNAP, los eventos y el día de la semana. Si cambia un precio o llega una promoción, la regla pide lo mismo.

## Las condiciones

Las métricas ya las registra el monitoreo: el costo de negocio semanal sale de `python -m monitoreo.desempeno`, el PSI de `GET /deriva` y los errores de `GET /metricas`. Las respuestas son **revisar** (mirar las señales y no cambiar nada), **ajustar** (reentrenar o corregir el modelo, sigue en producción) y **retirar** (la tabla pasa al promedio por producto).

| # | Respuesta | Métrica | Umbral | Períodos seguidos | Por qué ese número |
|---|---|---|---|---|---|
| 1 | Revisar | Costo de negocio semanal (`desempeno.py`) | > 2.86 (1.25 × 2.29, la alerta de `monitoreo.md`) | 1 semana | Una semana sola no justifica tocar el modelo: en las 55 semanas lo superó 10 veces, y en dos semanas seguidas dos veces (febrero y mayo de 2016), con el modelo igual de sano (promedio 2.60, desviación 0.27). Revisar solo cuesta leer las señales. |
| 2 | Ajustar | Costo de negocio semanal | > 3.40 | 2 semanas | Es el promedio más tres desviaciones (2.60 + 3 × 0.27 = 3.41); ninguna de las 55 semanas lo superó (el máximo fue 3.35). Dos, porque una semana alta puede ser un feriado y la verdad llega con 1 a 8 días de retraso. |
| 3 | Retirar | Costo de negocio semanal | > 3.90, o la condición 2 sigue cumpliéndose 4 semanas después de ajustar | 2 semanas | 3.90 es lo que cuesta no pedir nada (la línea base: 3.95 en toda la prueba): arriba de eso el modelo cuesta más que no usarlo. Un mes después de reentrenar ya llegó la verdad (1 a 8 días de retraso) de varias semanas con la versión nueva: si siguen altas, reentrenar no lo arregló. |
| 4 | Revisar | `alerta` de `GET /deriva` (PSI > 0.10, ventana de 700 ventas llena) | encendida | 2 semanas | Una ventana normal no pasó de 0.045; una alerta de dos semanas ya no es azar, sino un cambio de precios o de mezcla de tiendas, que casi no daña al modelo (con los precios +20%, el RMSE sube 3%). Por eso es revisar y no ajustar. |
| 5 | Retirar (solo la API; el lote sigue) | `errores_servidor` / `peticiones` de `GET /metricas` | > 5% | 1 hora | La API es para consultas puntuales; el pedido sale del lote, que puede esperar horas. Más de 1 de cada 20 peticiones con error 5xx durante una hora es un servicio roto, no un mal día. |

### Por grupo

Un grupo es donde un error cae sobre alguien distinto a quien eligió el modelo. Hay dos, y se miden por períodos de 4 semanas porque en una semana no hay casos suficientes: una tienda tiene unas 70 ventas por semana y los alimentos en días SNAP unas 110.

| # | Respuesta | Grupo y métrica desagregada | Umbral | Mínimo de casos | Períodos seguidos | Por qué ese número |
|---|---|---|---|---|---|---|
| 6 | Ajustar | **Alimentos en días SNAP** (`dept_id` FOODS_1 a FOODS_3 e `is_snap`): unidades que faltan por venta | > 1.25 | 300 ventas con verdad en el período | 2 períodos de 4 semanas | Promedio 0.92, desviación 0.13, máximo 1.23 en los 13 períodos; 1.25 es 2.4 desviaciones sobre el promedio y ninguno lo superó. En los alimentos de otros días el promedio es 0.77. Con menos de 300 ventas, una sola venta de 30 unidades mueve el promedio. Dos períodos seguidos para no ajustar por un mal mes. |
| 7 | Ajustar | **Cada tienda**: costo de negocio por unidad vendida de la tienda ÷ el de la cadena | > 1.25 | 200 ventas con verdad en el período | 2 períodos de 4 semanas | Promedio 1.01, desviación 0.09; 1.25 es 2.5 desviaciones. Solo 1 de 130 tienda-períodos lo superó (CA_4, 1.32), y no dos veces seguidas. Se mide por unidad vendida porque en pesos CA_3 siempre parece la peor (3.87 contra 2.56 de la cadena) solo porque vende más: por unidad es la mejor (1.83 contra 1.99). |

Las dos métricas se calculan con campos que `monitoreo/predicciones.jsonl` ya guarda (`dept_id`, `store_id`, `is_snap`, la estimación) unidos con las ventas reales; hoy las calcula `monitoreo/error_por_grupo.py` sobre la prueba.

## Qué riesgo justifica cada condición

- **1, 2 y 3 (operativo).** Cada unidad que falta cuesta 3 y cada unidad que sobra, 1 (los costos de la Semana 11). Las tres escalan el mismo riesgo: pedir mal todos los días a las 10 tiendas.
- **4 (operativo).** El modelo recibe entradas distintas de las que conoce y nadie lo sabría hasta que llegue el error, 1 a 8 días después.
- **5 (operativo).** Que quien consulta una predicción puntual reciba un error en lugar de un número.
- **6 (ético).** El beneficio SNAP solo se gasta en alimentos: cuando falta un alimento en un día SNAP, le falta a una familia que compra con ese beneficio y tiene menos margen para ir a otra tienda, y no tiene a quién reclamarle que el modelo pidió poco. El modelo no discrimina (por unidad vendida falla igual: 0.48 contra 0.45 de los alimentos en otros días); el grupo pesa porque ahí la falta se paga distinto.
- **7 (operativo y de equidad entre tiendas).** Una tienda que queda peor servida que las demás lo paga en ventas perdidas y en clientes, y su equipo no tiene cómo saber que es el modelo.

## Quién decide y quién se entera

| Respuesta | Decide | Se entera |
|---|---|---|
| Revisar | El autor del proyecto | Quien administra el proceso por lotes, en el reporte semanal |
| Ajustar | El autor del proyecto, con la aprobación de quien aprueba el presupuesto de inventario si el ajuste cambia cuánto se pide | El equipo de inventario de cada tienda, antes de que cambie la tabla, y quien administra el lote |
| Retirar | Quien aprueba el presupuesto de inventario, con el autor | El mismo día: el equipo de inventario de cada tienda, que pide con la tabla nocturna, y quien administra el lote |

En las condiciones 6 y 7 el aviso incluye el grupo, cuántas ventas lo respaldan y cuánto se aleja de la cadena.

## Qué tiene que cumplir una versión nueva para volver

1. En la prueba por fecha (el corte de 2015-04-30 o uno más reciente que incluya las semanas de la alerta), `rmse_prueba` menor que el del promedio por producto y `costo_negocio` menor que el de esa regla (2.75) y no peor que el de la versión retirada (2.61). Es el criterio de `docs/despliegue.md` para mover el alias `produccion`.
2. Ninguna de las condiciones 6 y 7 se cumple en esa prueba, con los mínimos de casos.
3. Cuatro semanas corriendo en paralelo, sin que se pida con ella, y ninguna condición de esta tabla se cumple con sus predicciones.
4. La referencia de deriva regenerada con sus datos de entrenamiento (`python -m monitoreo.simular_deriva`).
5. La aprobación de quien aprobó el retiro.

## Lo que el criterio no ve

- **Que las ventas no son la demanda.** Todo el criterio mide el error contra `UNITS`, lo que se vendió. Si el modelo pide poco, el producto se agota, las ventas quedan en lo que había en el estante y el error medido se achica: el modelo empeora y las condiciones 1 a 3 se ven mejor. Los datos traen `IS_SUSPECTED_STOCKOUT_*`, que no se usa en ningún lado.
- **Los productos de venta lenta.** `HOBBIES_2` y `HOUSEHOLD_2` cuestan 3.22 y 2.73 por unidad vendida contra 1.99 de la cadena, pero pesan 2% y 7% del costo y ninguna condición los vigila.
- **Un desgaste dentro del ruido.** Un empeoramiento de 5% (de 2.60 a 2.73) cabe en la desviación semanal (0.27) y casi no cruza 2.86.
- **Los productos nuevos.** Con 30% de ventas de productos que el modelo no conoce el costo sube 7% y el PSI no se mueve (`docs/monitoreo.md`, sección «Deriva»).
