"""El error del modelo de ventas por grupo, y lo que dicen los umbrales de
docs/criterio_retirada.md sobre las semanas de prueba.

Uso, desde psets/proyecto/:

    python -m monitoreo.error_por_grupo

Trabaja con los datos de prueba (de 2015-04-30 en adelante), como si fueran
la produccion: cada fila tiene su estimacion y sus ventas reales. Usa
servicio/modelo.joblib si existe; si no, entrena el bosque final.
RUTA_DATOS_PROYECTO apunta a otro CSV.

Compara tambien con la regla que reemplaza al modelo si se apaga: el
promedio de ventas de cada producto en el entrenamiento.
"""

import os

import numpy as np
import pandas as pd

from modelado.pipeline_proyecto import FECHA_CORTE, OBJETIVO, RUTA_DATOS
from monitoreo.desempeno import COSTO_FALTANTE, COSTO_SOBRANTE, COSTO_REFERENCIA, FACTOR_ALERTA, costo_negocio
from monitoreo.simular_deriva import cargar_o_entrenar, estimar

RUTA = os.environ.get("RUTA_DATOS_PROYECTO", RUTA_DATOS)

UMBRAL_REVISAR = FACTOR_ALERTA * COSTO_REFERENCIA   # 2.86: la alerta de docs/monitoreo.md
UMBRAL_AJUSTAR = 3.40
UMBRAL_RETIRAR = 3.90
SEMANAS_POR_PERIODO = 4


def con_error(filas, estimado):
    filas = filas.copy()
    filas["estimado"] = estimado
    filas["faltante"] = np.maximum(filas[OBJETIVO] - estimado, 0)
    filas["sobrante"] = np.maximum(estimado - filas[OBJETIVO], 0)
    filas["costo"] = COSTO_FALTANTE * filas["faltante"] + COSTO_SOBRANTE * filas["sobrante"]
    return filas


def resumen(grupo):
    return pd.Series({
        "ventas": len(grupo), "unidades_medias": grupo[OBJETIVO].mean(), "costo": grupo["costo"].mean(),
        "costo_por_unidad": grupo["costo"].sum() / grupo[OBJETIVO].sum(),
        "faltante": grupo["faltante"].mean(), "faltante_por_unidad": grupo["faltante"].sum() / grupo[OBJETIVO].sum(),
        "parte_del_costo": grupo["costo"].sum(),
    })


def rachas(marcas):
    """Las posiciones donde una marca (True/False) se cumple en dos periodos seguidos."""
    marcas = list(marcas)
    return [i for i in range(1, len(marcas)) if marcas[i] and marcas[i - 1]]


if __name__ == "__main__":
    datos = pd.read_csv(RUTA, low_memory=False)
    es_prueba = datos["DATE_KEY"] >= FECHA_CORTE
    entrenamiento, prueba = datos[~es_prueba], datos[es_prueba].reset_index(drop=True)
    modelo = cargar_o_entrenar(entrenamiento)

    prueba = con_error(prueba, estimar(modelo, prueba))
    completa = prueba  # toda la prueba, con las semanas de los extremos que no llegan a siete dias
    fecha = pd.to_datetime(prueba["DATE_KEY"].astype(str))
    prueba["semana"] = fecha.dt.to_period("W").dt.start_time
    completas = [s for s, g in prueba.groupby("semana") if g["DATE_KEY"].nunique() == 7]
    prueba = prueba[prueba["semana"].isin(completas)].copy()
    print(f"{len(prueba)} ventas de {len(completas)} semanas completas")

    # ---- el costo semanal contra los tres umbrales
    semanal = prueba.groupby("semana")["costo"].mean()
    print(f"\nCosto semanal: promedio {semanal.mean():.3f}, desviacion {semanal.std():.3f}, maximo {semanal.max():.3f}")
    for nombre, umbral in [("revisar", UMBRAL_REVISAR), ("ajustar", UMBRAL_AJUSTAR), ("retirar", UMBRAL_RETIRAR)]:
        marcas = semanal > umbral
        seguidas = rachas(marcas)
        print(f"  > {umbral:.2f} ({nombre}): {int(marcas.sum())} semanas; dos seguidas: "
              f"{[str(semanal.index[i].date()) for i in seguidas]}")

    # ---- los grupos se miden por periodos de 4 semanas completos (las semanas que sobran al final no entran)
    prueba["periodo"] = (prueba["semana"] - prueba["semana"].min()).dt.days // (7 * SEMANAS_POR_PERIODO)
    periodos_completos = prueba.groupby("periodo")["semana"].nunique()
    prueba = prueba[prueba["periodo"].isin(periodos_completos[periodos_completos == SEMANAS_POR_PERIODO].index)]
    total = resumen(prueba)
    print(f"\nGrupos: {len(prueba)} ventas de {prueba['semana'].nunique()} semanas, en "
          f"{prueba['periodo'].nunique()} periodos de {SEMANAS_POR_PERIODO} semanas")
    print(f"Total: costo {total['costo']:.4f}, costo por unidad vendida {total['costo_por_unidad']:.4f}, "
          f"faltante {total['faltante']:.4f}")

    # ---- por tienda, departamento y los alimentos en dias SNAP
    for columna in ["STORE_ID", "DEPT_ID"]:
        tabla = prueba.groupby(columna).apply(resumen, include_groups=False)
        tabla["parte_del_costo"] = tabla["parte_del_costo"] / tabla["parte_del_costo"].sum()
        print(f"\nPor {columna}:")
        print(tabla.round(3).to_string())

    prueba["alimentos_snap"] = (prueba["CAT_ID"] == "FOODS") & prueba["IS_SNAP"]
    prueba["alimentos_sin_snap"] = (prueba["CAT_ID"] == "FOODS") & ~prueba["IS_SNAP"]
    for nombre in ["alimentos_snap", "alimentos_sin_snap"]:
        print(f"\n{nombre}:", resumen(prueba[prueba[nombre]]).round(3).to_dict())

    # ---- por periodo de 4 semanas: cuantas ventas hay y que tanto se mueve cada metrica
    print("\nPor periodo de 4 semanas:")
    por_tienda = prueba.groupby(["STORE_ID", "periodo"]).apply(resumen, include_groups=False)
    por_tienda["razon"] = por_tienda["costo_por_unidad"] / prueba.groupby("periodo").apply(
        lambda g: g["costo"].sum() / g[OBJETIVO].sum(), include_groups=False).reindex(
        por_tienda.index.get_level_values("periodo")).to_numpy()
    print(f"  tienda: ventas por periodo {int(por_tienda['ventas'].min())}-{int(por_tienda['ventas'].max())}; "
          f"costo por unidad de la tienda / el de la cadena: promedio {por_tienda['razon'].mean():.3f}, "
          f"desviacion {por_tienda['razon'].std():.3f}, maximo {por_tienda['razon'].max():.3f}")
    for u in [1.25, 1.5]:
        print(f"    razon > {u}: {int((por_tienda['razon'] > u).sum())} de {len(por_tienda)} tienda-periodos; "
              f"tiendas {sorted(por_tienda.index[por_tienda['razon'] > u].get_level_values(0).unique())}")
    snap = prueba[prueba["alimentos_snap"]].groupby("periodo").apply(resumen, include_groups=False)
    sin = prueba[prueba["alimentos_sin_snap"]].groupby("periodo").apply(resumen, include_groups=False)
    print(f"  alimentos en dias SNAP: ventas por periodo {int(snap['ventas'].min())}-{int(snap['ventas'].max())}; "
          f"faltante promedio {snap['faltante'].mean():.3f}, desviacion {snap['faltante'].std():.3f}, maximo {snap['faltante'].max():.3f}")
    print(f"  alimentos otros dias: faltante promedio {sin['faltante'].mean():.3f}, desviacion {sin['faltante'].std():.3f}, "
          f"maximo {sin['faltante'].max():.3f}")
    for u in [1.1, 1.2, 1.25]:
        print(f"    faltante SNAP > {u}: {int((snap['faltante'] > u).sum())} de {len(snap)} periodos")

    # ---- la regla que reemplaza al modelo: el promedio de ventas del producto en el entrenamiento
    promedio = entrenamiento.groupby("ITEM_ID")[OBJETIVO].mean()
    regla = completa["ITEM_ID"].map(promedio).fillna(entrenamiento[OBJETIVO].mean()).to_numpy()
    real = completa[OBJETIVO].to_numpy(dtype=float)
    print(f"\nModelo contra reglas, en toda la prueba ({len(real)} ventas):")
    for nombre, estimado in [("modelo", completa["estimado"].to_numpy()), ("promedio del producto", regla),
                             ("linea base (mediana: siempre 0)", np.zeros(len(real)))]:
        print(f"  {nombre}: rmse {np.sqrt(np.mean((real - estimado) ** 2)):.4f}, costo {costo_negocio(real, estimado):.4f}, "
              f"unidades que faltan por venta {np.maximum(real - estimado, 0).mean():.3f}, "
              f"unidades que sobran por venta {np.maximum(estimado - real, 0).mean():.3f}")
    completa = completa.assign(costo_regla=COSTO_FALTANTE * np.maximum(real - regla, 0) + COSTO_SOBRANTE * np.maximum(regla - real, 0))
    print("  costo por tienda (modelo / regla):")
    print(completa.groupby("STORE_ID")[["costo", "costo_regla"]].mean().round(3).to_string())
