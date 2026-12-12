"""El monitor de deriva de datos del servicio.

Guarda las ultimas `ventana` ventas que recibio /prediccion y compara la
distribucion de sell_price, dept_id y store_id con la de entrenamiento
(servicio/referencia_deriva.json), con el PSI. Lo consulta GET /deriva.

La referencia y el umbral los deja monitoreo/simular_deriva.py: se
regeneran corriendolo de nuevo, desde psets/proyecto/:

    python -m monitoreo.simular_deriva

El monitor vive en memoria: se reinicia con el servicio y la alerta no se
enciende hasta que la ventana esta llena.
"""

import json
import os
from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np

CARPETA = Path(__file__).parent
RUTA_REFERENCIA = Path(os.environ.get("RUTA_REFERENCIA_DERIVA", CARPETA / "referencia_deriva.json"))

MINIMO = 0.0001


def cargar_referencia(ruta=RUTA_REFERENCIA):
    with open(ruta, encoding="utf-8") as archivo:
        return json.load(archivo)


def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla. `cortes` son los limites
    interiores: con 9 cortes hay 10 casillas, la primera hasta el primer
    corte y la ultima desde el ultimo, abiertas. Los valores vacios (None o
    NaN) no cuentan. Si no queda ninguno, devuelve ceros."""
    valores = [v for v in valores if v is not None and not np.isnan(v)]
    if not valores:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(valores, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / len(valores)


def proporciones_categoricas(valores, categorias):
    """Proporcion de los valores en cada categoria, en el orden de
    `categorias`. Un valor que no esta en `categorias` no cuenta en ninguna
    casilla, pero si en el total."""
    valores = list(valores)
    if not valores:
        return np.zeros(len(categorias))
    return np.array([sum(1 for v in valores if v == categoria) for categoria in categorias]) / len(valores)


def psi(referencia, actual):
    """El PSI entre dos listas de proporciones, con MINIMO en las casillas vacias."""
    referencia = np.clip(referencia, MINIMO, None)
    actual = np.clip(actual, MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=None, umbral=None):
        self.features = referencia["features"]
        self.ventana = ventana if ventana is not None else referencia["ventana"]
        self.umbral = umbral if umbral is not None else referencia["umbral"]
        self.valores = {nombre: deque(maxlen=self.ventana) for nombre in self.features}
        self.candado = Lock()

    def registrar(self, venta):
        """Agrega una venta (un diccionario con sell_price, dept_id y store_id)
        y deja solo las ultimas `ventana`."""
        with self.candado:
            for nombre, valores in self.valores.items():
                valores.append(venta.get(nombre))

    def psi_por_feature(self, valores):
        """El PSI de cada feature de la referencia, redondeado a 4 decimales.
        `valores` es un diccionario: nombre de la feature -> lista de valores."""
        resultado = {}
        for nombre, ref in self.features.items():
            if ref["tipo"] == "numerica":
                actual = proporciones_numericas(valores[nombre], ref["cortes"])
            else:
                actual = proporciones_categoricas(valores[nombre], ref["categorias"])
            resultado[nombre] = round(psi(ref["proporciones"], actual), 4)
        return resultado

    def estado(self):
        """El PSI de la ventana actual y si hay alerta: True solo si la
        ventana esta llena y algun PSI supera el umbral."""
        with self.candado:
            valores = {nombre: list(v) for nombre, v in self.valores.items()}
        n = len(next(iter(valores.values())))
        if n == 0:
            return {"ventas_en_ventana": 0, "ventana": self.ventana, "umbral": self.umbral, "psi": {}, "alerta": False}
        psis = self.psi_por_feature(valores)
        alerta = n >= self.ventana and max(psis.values()) > self.umbral
        return {"ventas_en_ventana": n, "ventana": self.ventana, "umbral": self.umbral,
                "psi": psis, "alerta": bool(alerta)}
