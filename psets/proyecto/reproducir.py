import json
import urllib.request

import pandas as pd

from modelado.pipeline_proyecto import FECHA_CORTE, RUTA_DATOS

SEMANAS = 8        # cuantas semanas reproducir
POR_SEMANA = 300   # predicciones por semana

datos = pd.read_csv(RUTA_DATOS, low_memory=False)
prueba = datos[datos["DATE_KEY"] >= FECHA_CORTE].copy()
prueba["semana"] = pd.to_datetime(prueba["DATE_KEY"].astype(str)).dt.to_period("W")
semanas = sorted(prueba["semana"].unique())[1:SEMANAS + 1]  # la primera semana viene incompleta

for semana in semanas:
    for fila in prueba[prueba["semana"] == semana].sample(POR_SEMANA, random_state=1).itertuples():
        venta = {
            "item_id": fila.ITEM_ID, "dept_id": fila.DEPT_ID, "store_id": fila.STORE_ID,
            "sell_price": None if pd.isna(fila.SELL_PRICE) else float(fila.SELL_PRICE),
            "wday": int(fila.WDAY), "semana_del_anio": int(fila.WM_WEEK_OF_YEAR),
            "is_snap": bool(fila.IS_SNAP), "is_weekend": bool(fila.IS_WEEKEND),
            "is_event_day": bool(fila.IS_EVENT_DAY), "is_pre_launch": bool(fila.IS_PRE_LAUNCH),
            "fecha": str(fila.DATE),
        }
        peticion = urllib.request.Request("http://localhost:8000/prediccion", json.dumps(venta).encode(),
                                          {"Content-Type": "application/json"})
        urllib.request.urlopen(peticion).read()
    print("semana", semana, "lista")