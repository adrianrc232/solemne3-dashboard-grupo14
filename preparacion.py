import numpy as np
import pandas as pd

OBJETIVO = "default payment next month"
DEMOGRAFICAS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
NOMINALES = ["SEX", "EDUCATION", "MARRIAGE"]
ESTADOS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
FACTURAS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAGOS = [f"PAY_AMT{i}" for i in range(1, 7)]
FINANCIERAS = ["LIMIT_BAL", *ESTADOS, *FACTURAS, *PAGOS]
PREDICTORAS = ["LIMIT_BAL", *DEMOGRAFICAS, *ESTADOS, *FACTURAS, *PAGOS]
NUEVAS = ["USO_CUPO", "MESES_ATRASO", "ATRASO_MAXIMO", "PROPORCION_PAGADA", "CAMBIO_DEUDA"]


def recodificar(datos):
    salida = datos.copy()
    if "EDUCATION" in salida:
        salida["EDUCATION"] = salida["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    if "MARRIAGE" in salida:
        salida["MARRIAGE"] = salida["MARRIAGE"].replace({0: 3})
    return salida


def crear_variables(datos):
    salida = datos.copy()
    facturado = salida[FACTURAS[1:]].clip(lower=0).sum(axis=1)
    pagado = salida[PAGOS[:5]].sum(axis=1)
    salida["USO_CUPO"] = salida["BILL_AMT1"] / salida["LIMIT_BAL"]
    salida["MESES_ATRASO"] = (salida[ESTADOS] >= 1).sum(axis=1)
    salida["ATRASO_MAXIMO"] = salida[ESTADOS].max(axis=1).clip(lower=0)
    proporcion = pd.Series(np.where(facturado > 0, pagado / facturado.where(facturado > 0, 1), 1.0), index=salida.index)
    salida["PROPORCION_PAGADA"] = proporcion.clip(0, 2)
    salida["CAMBIO_DEUDA"] = (salida["BILL_AMT1"] - salida["BILL_AMT6"]) / salida["LIMIT_BAL"]
    return salida
