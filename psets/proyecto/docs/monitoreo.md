# Monitoreo del modelo de ventas en producción

El modelo se sirve por lotes (cada noche, 7 días hacia adelante) y también por la API de `servicio/` para consultas puntuales; ver `despliegue.md`. Lo que se vigila es lo mismo en los dos casos: que el servicio responda bien (sistema) y que el modelo acierte (modelo). Que el servicio responda en milisegundos y devuelva 200 no dice nada sobre si las unidades estimadas son buenas.

## Las métricas

| Métrica | Tipo | De dónde sale | Cuándo se conoce | Umbral de alerta |
|---|---|---|---|---|
| Disponibilidad | sistema | `GET /salud` | al instante | no responde, o `version_modelo` distinta de la esperada |
| Latencia p50 y p95 | sistema | `GET /metricas` (middleware de `servicio/api.py`) | al instante, por petición | p95 > 200 ms |
| Errores de servidor (5xx) | sistema | `GET /metricas` | al instante | cualquiera: `errores_servidor` > 0 |
| Errores de validación (422) | sistema (contrato con quien llama) | `GET /metricas` | al instante | más del 5% de las peticiones |
| Fracción de peticiones sin precio | modelo, indirecta (calidad de la entrada) | `monitoreo/predicciones.jsonl` (`sell_price` vacío), vía `monitoreo/desempeno.py` | el mismo día | una semana con más del doble que la anterior |
| Promedio de `unidades_estimadas` por semana | modelo, indirecta (deriva de la salida) | `monitoreo/predicciones.jsonl`, vía `monitoreo/desempeno.py` | el mismo día | se aleja más del 30% de la semana anterior |
| RMSE semanal, por versión | modelo (desempeño) | predicciones unidas con las ventas reales (`UNITS`), `monitoreo/desempeno.py` | cuando cierra el día predicho: de 1 a 8 días después de la predicción | > 1.25 × 2.93 (la referencia de prueba), es decir, > 3.67 |
| Costo de negocio semanal, por versión (faltante 3, sobrante 1) | modelo (desempeño, la métrica del negocio) | igual que el RMSE | igual que el RMSE | > 1.25 × 2.29 (promedio de la validación temporal), es decir, > 2.86 |

## Qué dice cada grupo, y qué no

- **Sistema.** Dice si el servicio está vivo, rápido y recibe peticiones bien formadas. No dice nada de la calidad de las estimaciones: un modelo que ya no acierta sigue respondiendo 200 en 10 ms.
- **Indirectas (sin la verdad).** Se calculan el mismo día y avisan que cambió lo que el modelo recibe o responde: más productos sin precio, o estimaciones que suben o bajan de golpe. No dicen cuánto se equivoca; un cambio puede ser real (una promoción) y el modelo seguir acertando.
- **Desempeño (con la verdad).** Es la única que mide el error de verdad, y llega con retraso: las ventas de un día se conocen al cerrarlo, así que una semana solo tiene RMSE completo cuando termina su último día. Mientras tanto, solo se pueden mirar las indirectas.

## Cómo se calcula

- `GET /metricas` devuelve `peticiones`, `errores_validacion`, `errores_servidor`, `latencia_p50_ms` y `latencia_p95_ms`. Están en memoria: se reinician cuando se reinicia el servicio.
- Cada predicción queda en `monitoreo/predicciones.jsonl` con `id_prediccion`, `momento`, `version_modelo`, la entrada (incluida `fecha`, el día que se predice) y `unidades_estimadas`. La unión con las ventas reales es por producto, tienda y fecha: por eso `fecha` es parte de la petición aunque el modelo no la use.
- `python -m monitoreo.desempeno` (desde `psets/proyecto/`) imprime el error por semana y versión, las señales sin la verdad y las alertas.

## Deriva

Lo que se vigila es si lo que recibe el servicio se aleja de lo que vio el modelo al entrenar. `GET /deriva` calcula el PSI de tres entradas (`sell_price`, `dept_id` y `store_id`) entre las últimas 700 ventas que recibió el servicio y las 159,871 filas del entrenamiento (antes del 2015-04-30), y dice si hay alerta: algún PSI sobre el umbral, con la ventana llena. 700 es lo que llega en una semana: en la prueba, la mediana son 717 filas por semana. El monitor es `servicio/deriva.py`; la referencia (los cortes por decil del precio y las proporciones de departamento y de tienda), la ventana y el umbral están en `servicio/referencia_deriva.json`. Los dos salen de `python -m monitoreo.simular_deriva` (desde `psets/proyecto/`), que es también la simulación de abajo.

### La simulación

Con los datos de prueba, que el modelo no vio. Cada caso mide 200 ventanas de 700 ventas al azar; la tabla muestra el promedio de las ventanas. Los dos casos de deriva conceptual cambian las ventas reales y dejan las entradas como estaban.

| Caso | Tipo | PSI precio | PSI departamento | PSI tienda | RMSE | Costo de negocio | Ventanas en alerta (umbral 0.10) |
|---|---|---|---|---|---|---|---|
| Normal (sin cambios) | | 0.0162 | 0.0087 | 0.0132 | 2.87 | 2.61 | 0% |
| Los precios suben 20% | datos | 0.1513 | 0.0088 | 0.0135 | 2.95 | 2.66 | 97% |
| Las tiendas de CA pasan de 40% a 67% de las ventas | datos | 0.0163 | 0.0088 | 0.3013 | 2.94 | 2.68 | 100% |
| 30% de las ventas son de productos que el modelo no conoce | datos | 0.0167 | 0.0082 | 0.0135 | 2.98 | 2.79 | 0% |
| La demanda sube 30% (una promoción) | concepto | 0.0161 | 0.0084 | 0.0124 | 3.76 | 3.63 | 0% |
| Los días SNAP venden 30% más | concepto | 0.0154 | 0.0082 | 0.0125 | 3.12 | 2.95 | 0% |

Cuánto se mueve el PSI cuando nada cambia: en las 200 ventanas normales el más alto fue 0.0446, y en las 55 semanas completas de la prueba, tal como pasaron, 0.0337 (promedio 0.0178). Esas semanas tuvieron un RMSE promedio de 2.84 y un costo de negocio de 2.60. El RMSE y el costo de negocio son las métricas de la Semana 11 (con la referencia de 2.93 y 2.29 de la sección anterior; la prueba completa da 2.93 y 2.61).

### El umbral

El umbral es **0.10**. Se eligió con esta tabla, que cuenta las ventanas que habrían encendido la alerta con cada umbral:

| Umbral | Falsas alarmas (200 ventanas normales y 55 semanas reales) | Precios +20% | Tiendas de CA 67% |
|---|---|---|---|
| 0.05 | 0% | 100% | 100% |
| 0.10 | 0% | 97% | 100% |
| 0.15 | 0% | 48% | 100% |
| 0.20 | 0% | 4% | 100% |
| 0.25 | 0% | 0% | 87% |

0.10 es más del doble del PSI más alto que alcanzó una ventana normal (0.0446), así que no hubo una sola falsa alarma, y es el más alto de la tabla que todavía detecta casi siempre el aumento de precios. Con 0.15 o más se pierde justo la deriva más probable (los precios), porque con ese 20% el PSI del precio promedia 0.15. Con 0.05 habría quedado a un paso del azar (0.0446). La contrapartida: con 0.10 la alerta se enciende también con cambios que casi no dañan al modelo (con los precios +20% el RMSE sube de 2.87 a 2.95, un 3%). Por eso la respuesta a una alerta de deriva que no viene con una alerta de desempeño es revisar qué cambió, no reentrenar.

### Qué deriva no detecta la alerta

- **Deriva conceptual.** Si cambia cuánto se vende con las mismas entradas, el PSI no se mueve: con la demanda +30% el PSI queda en 0.016, igual que en una ventana normal, y el RMSE sube 31% (de 2.87 a 3.76) y el costo de negocio 39% (de 2.61 a 3.63). Solo la métrica de desempeño la ve, y con el retraso de 1 a 8 días de la tabla de arriba. Con los días SNAP +30% pasa lo mismo, más suave porque solo toca un tercio de las filas (RMSE 3.12).
- **Productos que el modelo no conoce.** La alerta no mira `item_id`, que son 3,049 casillas. Con 30% de ventas de productos nuevos el PSI no se mueve (0.0167) y el costo de negocio sube 7% (de 2.61 a 2.79).
- **Las entradas que no mira.** `is_snap`, `is_event_day`, `is_weekend`, `semana_del_anio` y `wday` no tienen PSI: salen del calendario y cambian de forma conocida. Los precios vacíos tampoco: los cubre la fracción de peticiones sin precio de la tabla de métricas.
- **Un cambio chico en un grupo.** Si una sola tienda o un solo departamento cambia, el PSI de toda la feature lo diluye: una tienda que pasa de 10% a 20% de las ventas da un PSI de tienda de 0.08, bajo el umbral.
- **Un desgaste lento.** La referencia es el entrenamiento y no se mueve: un cambio lento de precios acaba encendiendo la alerta, y después de reentrenar hay que regenerar la referencia (`python -m monitoreo.simular_deriva`), o la alerta queda encendida para siempre.
