import csv
import io
import re

import pandas as pd

from preparacion import ESTADOS, FACTURAS, FINANCIERAS, PAGOS

MAX_REGISTROS = 1000
MESES = ["septiembre", "agosto", "julio", "junio", "mayo", "abril"]

ETIQUETAS = {"LIMIT_BAL": "Crédito otorgado (NT$)"}
for mes, estado, factura, pago in zip(MESES, ESTADOS, FACTURAS, PAGOS):
    ETIQUETAS[estado] = f"Estado de pago de {mes}"
    ETIQUETAS[factura] = f"Monto facturado en {mes} (NT$)"
    ETIQUETAS[pago] = f"Monto pagado en {mes} (NT$)"


def nombre(columna):
    return f"{ETIQUETAS[columna]} [{columna}]"


def revisar_valor(columna, valor):
    """Devuelve el entero y un mensaje de error; el mensaje es None si el valor es válido."""
    texto = "" if pd.isna(valor) else str(valor).strip()
    if not texto:
        return None, "está vacío. Ingresa un valor"
    if not re.fullmatch(r"[+-]?[0-9]+", texto):
        return None, "no es un número entero válido. Usa solo dígitos, sin decimales, símbolos ni separador de miles"
    if len(texto.lstrip("+-").lstrip("0")) > 9:
        return None, "es demasiado grande. Revisa el monto"
    numero = int(texto)
    if columna == "LIMIT_BAL" and numero <= 0:
        return None, "debe ser mayor que 0"
    if columna in ESTADOS and not -2 <= numero <= 9:
        return None, "debe ser un código entre -2 y 9"
    if columna in PAGOS and numero < 0:
        return None, "no puede ser negativo"
    return numero, None


def leer_csv(contenido):
    """Lee un CSV separado por comas o punto y coma. Devuelve la tabla y la lista de errores."""
    try:
        texto = contenido.decode("utf-8-sig")
        encabezado = texto.splitlines()[0] if texto.strip() else ""
        separador = ";" if encabezado.count(";") > encabezado.count(",") else ","
        filas = [f for f in csv.reader(io.StringIO(texto, newline=""), delimiter=separador) if any(v.strip() for v in f)]
    except (UnicodeDecodeError, csv.Error):
        return None, ["No se pudo leer el archivo. Guárdalo como CSV UTF-8; la plantilla sirve de guía."]
    if not filas:
        return None, ["El archivo está vacío. Usa la plantilla y agrega al menos una fila con datos."]

    columnas = [c.strip() for c in filas[0]]
    repetidas = sorted({c or "(sin nombre)" for c in columnas if columnas.count(c) > 1})
    if repetidas:
        return None, [f"Hay columnas repetidas: {', '.join(repetidas)}. Deja cada nombre una sola vez."]
    errores = [
        f"Registro {i}: tiene {len(f)} valores y debería tener {len(columnas)}. "
        "Revisa si faltan datos o si hay separadores de miles."
        for i, f in enumerate(filas[1:], start=1) if len(f) != len(columnas)
    ]
    return (None, errores) if errores else (pd.DataFrame(filas[1:], columns=columnas, dtype=object), [])


def validar_registros(tabla):
    """Devuelve los registros como enteros y la lista de errores."""
    faltan = [c for c in FINANCIERAS if c not in tabla.columns]
    if faltan:
        return None, [f"Faltan columnas: {', '.join(faltan)}. Agrégalas con esos nombres exactos."]
    if tabla.empty:
        return None, ["No hay registros. Agrega al menos una fila con datos."]
    if len(tabla) > MAX_REGISTROS:
        return None, [f"Hay {len(tabla)} registros y el máximo es {MAX_REGISTROS}. Divide el archivo."]

    errores, limpia = [], {}
    for columna in FINANCIERAS:
        limpia[columna] = []
        for fila, valor in enumerate(tabla[columna], start=1):
            numero, mensaje = revisar_valor(columna, valor)
            limpia[columna].append(numero)
            if mensaje:
                prefijo = f"Registro {fila}: " if len(tabla) > 1 else ""
                errores.append(f"{prefijo}{nombre(columna)} {mensaje}.")

    if errores:
        return None, errores
    return pd.DataFrame(limpia).astype("int64"), []


def fuera_de_rango(registros, rangos):
    """Devuelve, por registro, las variables fuera de lo visto en el entrenamiento."""
    return [
        [c for c in FINANCIERAS if not rangos[c][0] <= fila[c] <= rangos[c][1]]
        for _, fila in registros.iterrows()
    ]
