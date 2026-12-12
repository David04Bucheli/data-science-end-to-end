"""Simulacion de deriva del modelo de ventas: cuanto se mueve el PSI cuando
nada cambia, que hace con una deriva de datos y con una conceptual, y que
umbral conviene para la alerta de GET /deriva.

Uso, desde psets/proyecto/:

    python -m monitoreo.simular_deriva

Trabaja con los datos de prueba (de 2015-04-30 en adelante), que el modelo
no vio al entrenar, en ventanas de VENTANA ventas: lo que recibe el
servicio en una semana (la mediana de la prueba son 717 filas por semana).
Usa servicio/modelo.joblib si existe; si no, entrena el bosque final
(min_samples_leaf=20). RUTA_DATOS_PROYECTO apunta a otro CSV.

Deja dos archivos:

    servicio/referencia_deriva.json   la referencia y el umbral que lee el servicio
    monitoreo/simulacion_deriva.csv   la tabla de la simulacion, para docs/monitoreo.md
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import COLUMNAS_ENTRADA, FECHA_CORTE, OBJETIVO, RUTA_DATOS, agregar_features, construir_preparacion
from monitoreo.desempeno import COSTO_REFERENCIA, FACTOR_ALERTA, RMSE_REFERENCIA, costo_negocio
from servicio.deriva import MonitorDeDeriva, proporciones_categoricas, proporciones_numericas

RAIZ = Path(__file__).resolve().parent.parent
RUTA = os.environ.get("RUTA_DATOS_PROYECTO", RUTA_DATOS)

VENTANA = 700        # ventas por ventana: una semana de lo que recibe el servicio
N_VENTANAS = 200     # ventanas al azar por caso
SEMILLA = 42
UMBRALES = [0.05, 0.10, 0.15, 0.20, 0.25]
UMBRAL = 0.10        # el elegido, con la tabla de falsas alarmas y detecciones que imprime este script

# feature del servicio -> columna de los datos
FEATURES = {"sell_price": "SELL_PRICE", "dept_id": "DEPT_ID", "store_id": "STORE_ID"}


def construir_referencia(entrenamiento):
    """La distribucion de las tres features en el entrenamiento: los 9 cortes
    por decil del precio, y las categorias de departamento y tienda."""
    precios = entrenamiento["SELL_PRICE"].dropna()
    cortes = sorted({round(float(c), 2) for c in np.quantile(precios, np.arange(1, 10) / 10)})
    features = {"sell_price": {
        "tipo": "numerica", "cortes": cortes,
        "proporciones": [round(float(p), 6) for p in proporciones_numericas(precios.tolist(), cortes)],
    }}
    for nombre, columna in [("dept_id", "DEPT_ID"), ("store_id", "STORE_ID")]:
        categorias = sorted(entrenamiento[columna].unique())
        features[nombre] = {
            "tipo": "categorica", "categorias": categorias,
            "proporciones": [round(float(p), 6) for p in proporciones_categoricas(entrenamiento[columna], categorias)],
        }
    return {"ventana": VENTANA, "umbral": UMBRAL, "filas_de_referencia": int(len(entrenamiento)), "features": features}


def cargar_o_entrenar(entrenamiento):
    ruta_modelo = RAIZ / "servicio" / "modelo.joblib"
    if ruta_modelo.exists():
        print(f"Modelo: {ruta_modelo.relative_to(RAIZ)}")
        return joblib.load(ruta_modelo)
    print("Modelo: servicio/modelo.joblib no existe, se entrena el bosque final (min_samples_leaf=20)")
    modelo = Pipeline([
        ("preparar", construir_preparacion()),
        ("modelo", RandomForestRegressor(n_estimators=100, min_samples_leaf=20, random_state=42, n_jobs=-1)),
    ])
    modelo.fit(agregar_features(entrenamiento)[COLUMNAS_ENTRADA], entrenamiento[OBJETIVO])
    return modelo


def estimar(modelo, filas):
    return np.maximum(modelo.predict(agregar_features(filas)[COLUMNAS_ENTRADA]), 0)


def redondeo_al_azar(x, rng):
    """Redondea cada valor hacia arriba o hacia abajo con probabilidad igual a su parte decimal:
    conserva el promedio (las unidades son enteras, y 1.3 x 1 no puede ser 1.3 unidades)."""
    piso = np.floor(x)
    return piso + (rng.random(len(x)) < x - piso)


def ventanas(n_filas, pesos, rng):
    p = None if pesos is None else pesos / pesos.sum()
    return [rng.choice(n_filas, VENTANA, replace=False, p=p) for _ in range(N_VENTANAS)]


def medir(monitor, prueba, real, estimado, indices):
    """El PSI de cada feature y el error del modelo en cada ventana."""
    filas = []
    for idx in indices:
        valores = {nombre: prueba[columna].to_numpy()[idx].tolist() for nombre, columna in FEATURES.items()}
        psis = monitor.psi_por_feature(valores)
        r, e = real[idx], estimado[idx]
        filas.append({**{f"psi_{k}": v for k, v in psis.items()}, "psi_max": max(psis.values()),
                      "rmse": float(np.sqrt(np.mean((r - e) ** 2))), "costo_negocio": costo_negocio(r, e)})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    datos = pd.read_csv(RUTA, low_memory=False)
    es_prueba = datos["DATE_KEY"] >= FECHA_CORTE
    entrenamiento, prueba = datos[~es_prueba], datos[es_prueba].reset_index(drop=True)
    modelo = cargar_o_entrenar(entrenamiento)

    referencia = construir_referencia(entrenamiento)
    monitor = MonitorDeDeriva(referencia)
    rng = np.random.default_rng(SEMILLA)

    real = prueba[OBJETIVO].to_numpy(dtype=float)
    estimado = estimar(modelo, prueba)
    print(f"Prueba: {len(prueba)} filas. rmse {np.sqrt(np.mean((real - estimado) ** 2)):.4f}, "
          f"costo_negocio {costo_negocio(real, estimado):.4f}")

    # ---- 1. semanas normales: las semanas de calendario de la prueba, tal como pasaron
    fecha = pd.to_datetime(prueba["DATE_KEY"].astype(str))
    semana = fecha.dt.to_period("W").dt.start_time.dt.date
    completas = [s for s, g in prueba.groupby(semana) if g["DATE_KEY"].nunique() == 7]
    semanas = medir(monitor, prueba, real, estimado, [np.flatnonzero((semana == s).to_numpy()) for s in completas])
    semanas.insert(0, "semana", completas)
    print(f"\nSemanas reales de la prueba: {len(semanas)} (de {int(prueba.groupby(semana).size().min())} a "
          f"{int(prueba.groupby(semana).size().max())} filas)")
    print(semanas[["psi_sell_price", "psi_dept_id", "psi_store_id", "psi_max", "rmse", "costo_negocio"]].describe().loc[["mean", "max"]].round(4).to_string())

    # ---- 2. los casos: cada uno cambia los datos de prueba y mide 200 ventanas al azar
    n = len(prueba)
    casos = {}
    casos["Normal (sin cambios)"] = dict(tipo="normal", prueba=prueba, real=real, estimado=estimado, pesos=None)

    caro = prueba.copy()
    caro["SELL_PRICE"] = caro["SELL_PRICE"] * 1.2
    casos["Datos: los precios suben 20%"] = dict(tipo="datos", prueba=caro, real=real, estimado=estimar(modelo, caro), pesos=None)

    pesos = np.where(prueba["STORE_ID"].str.startswith("CA_"), 3.0, 1.0)
    casos["Datos: las tiendas de CA pasan de 40% a 67% de las ventas"] = dict(
        tipo="datos", prueba=prueba, real=real, estimado=estimado, pesos=pesos)

    nuevo = prueba.copy()
    es_nuevo = rng.random(n) < 0.30
    nuevo.loc[es_nuevo, "ITEM_ID"] = [f"NUEVO_{i}" for i in range(int(es_nuevo.sum()))]
    casos["Datos: 30% de las ventas son de productos que el modelo no conoce"] = dict(
        tipo="datos", prueba=nuevo, real=real, estimado=estimar(modelo, nuevo), pesos=None)

    casos["Concepto: la demanda sube 30% (una promocion)"] = dict(
        tipo="concepto", prueba=prueba, real=redondeo_al_azar(real * 1.3, rng), estimado=estimado, pesos=None)

    es_snap = prueba["IS_SNAP"].to_numpy()
    casos["Concepto: los dias SNAP venden 30% mas"] = dict(
        tipo="concepto", prueba=prueba, real=redondeo_al_azar(np.where(es_snap, real * 1.3, real), rng),
        estimado=estimado, pesos=None)

    resultados = {}
    for nombre, caso in casos.items():
        indices = ventanas(n, caso["pesos"], rng)
        resultados[nombre] = (caso["tipo"], medir(monitor, caso["prueba"], caso["real"], caso["estimado"], indices))

    # ---- 3. la tabla, y el umbral
    filas = []
    for nombre, (tipo, m) in resultados.items():
        fila = {"caso": nombre, "tipo": tipo,
                "psi_sell_price": m["psi_sell_price"].mean(), "psi_dept_id": m["psi_dept_id"].mean(),
                "psi_store_id": m["psi_store_id"].mean(), "psi_max_maximo": m["psi_max"].max(),
                "rmse": m["rmse"].mean(), "costo_negocio": m["costo_negocio"].mean()}
        for u in UMBRALES:
            fila[f"alerta_{u:.2f}"] = (m["psi_max"] > u).mean()
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    print(f"\nCasos ({N_VENTANAS} ventanas de {VENTANA} ventas por caso; PSI y error promedio de las ventanas):")
    print(tabla.drop(columns="tipo").round(4).to_string(index=False))
    tabla.round(4).to_csv(RAIZ / "monitoreo" / "simulacion_deriva.csv", index=False)

    normales = resultados["Normal (sin cambios)"][1]
    print(f"\nPSI mas alto en ventanas normales: {normales['psi_max'].max():.4f} (al azar), "
          f"{semanas['psi_max'].max():.4f} (semanas reales)")
    print("Umbral | falsas alarmas (al azar / semanas reales) | detecciones: " + " | ".join(
        nombre.split(": ")[1][:26] for nombre in list(resultados)[1:]))
    for u in UMBRALES:
        deteccion = [f"{(m['psi_max'] > u).mean():.2f}" for _, m in list(resultados.values())[1:]]
        print(f"{u:.2f}   | {(normales['psi_max'] > u).mean():.3f} / {(semanas['psi_max'] > u).mean():.3f} | " + " | ".join(deteccion))

    # ---- 4. las semanas reales contra las alertas de desempeno y de deriva
    semanas["alerta_rmse"] = semanas["rmse"] > FACTOR_ALERTA * RMSE_REFERENCIA
    semanas["alerta_costo"] = semanas["costo_negocio"] > FACTOR_ALERTA * COSTO_REFERENCIA
    semanas["alerta_deriva"] = semanas["psi_max"] > UMBRAL
    print(f"\nSemanas reales con alerta (rmse > {FACTOR_ALERTA * RMSE_REFERENCIA:.2f}, costo > {FACTOR_ALERTA * COSTO_REFERENCIA:.2f}, "
          f"PSI > {UMBRAL}):")
    print(semanas[["alerta_rmse", "alerta_costo", "alerta_deriva"]].sum().to_string())
    for alerta in ["alerta_rmse", "alerta_costo"]:
        print(f"{alerta}:", [str(s) for s in semanas.loc[semanas[alerta], "semana"]])

    with open(RAIZ / "servicio" / "referencia_deriva.json", "w", encoding="utf-8") as archivo:
        json.dump(referencia, archivo, indent=2, ensure_ascii=False)
        archivo.write("\n")
    print("\nGuardado: servicio/referencia_deriva.json y monitoreo/simulacion_deriva.csv")
