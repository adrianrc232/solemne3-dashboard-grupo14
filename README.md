# Riesgo de incumplimiento de pago · Grupo 14

Dashboard de la Solemne III de Introducción a la Ciencia de Datos. Muestra los resultados de un modelo de clasificación y permite evaluar clientes nuevos con un formulario o un archivo CSV.

## Ejecutar la aplicación

Requiere **Python 3.12**. Descarga o clona la carpeta completa y abre una terminal en ella.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS o Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Abre http://localhost:8501 en el navegador. Para cerrar la aplicación, presiona `Ctrl + C` en la terminal. No hace falta ejecutar los cuadernos antes.

## Ejecutar los cuadernos

En Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cuadernos.txt
.\.venv\Scripts\python.exe -m notebook
```

En macOS o Linux, cambia `.\.venv\Scripts\python.exe` por `.venv/bin/python`.

Ejecuta primero el Cuaderno 1 y después el Cuaderno 2, los dos de principio a fin. La semilla es 14. El Cuaderno 2 vuelve a crear los archivos de `modelo/`.

## Formato del CSV

- 19 columnas, una fila por cliente y como máximo 1.000 filas. La plantilla se descarga desde la aplicación.
- Separador: coma o punto y coma. Codificación: UTF-8.
- Números enteros, sin símbolos ni separador de miles. Montos en dólares taiwaneses (NT$).
- `LIMIT_BAL` debe ser mayor que 0, los `PAY_AMT` no pueden ser negativos y los estados de pago van de -2 a 9.
- Los `BILL_AMT` pueden ser negativos si hay saldo a favor.

Si hay un dato inválido o incompleto, la aplicación indica cuál corregir y sigue funcionando.

## Archivos

| Archivo | Contenido |
|---|---|
| `app.py` | Dashboard |
| `preparacion.py` | Preparación de datos que usan el modelo y la aplicación |
| `validacion.py` | Revisión de los datos ingresados |
| `textos.json` | Hallazgo e implicación que muestra el dashboard |
| `criterio_exito.json` | Criterio registrado antes de modelar |
| `modelo/` | Modelo entrenado y resultados de la prueba |
| `datos/` | Datos originales y muestra del Grupo 14 |
| `Cuaderno_1_Comprension_datos.ipynb` | Comprensión de los datos |
| `Cuaderno_2_Preparacion_modelado_evaluacion.ipynb` | Preparación, modelado y evaluación |

## Fuente de los datos

Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

Licencia: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se seleccionó una muestra del 80 % y se transformaron los datos; los cambios están en los cuadernos.
