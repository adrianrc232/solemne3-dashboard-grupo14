import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preparacion import ESTADOS, FACTURAS, FINANCIERAS, PAGOS, crear_variables
from validacion import ETIQUETAS, MAX_REGISTROS, MESES, fuera_de_rango, leer_csv, nombre, validar_registros

BASE = Path(__file__).parent
AZUL, NARANJA, TINTA, TINTA_2, GRIS = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"
URL_UCI = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"

CODIGOS_ESTADO = {
    -2: "-2: código sin descripción en UCI", -1: "-1: al día", 0: "0: código sin descripción en UCI",
    1: "1: un mes de atraso", **{i: f"{i}: {i} meses de atraso" for i in range(2, 9)},
    9: "9: nueve meses de atraso o más",
}
EJEMPLO = dict(zip(FINANCIERAS, [
    50000, 2, 2, 0, 0, 0, 0,
    48000, 47000, 45500, 44000, 42500, 41000,
    0, 2000, 2000, 2000, 2000, 2000,
]))

st.set_page_config(page_title="Riesgo de incumplimiento de pago", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE / "modelo" / "modelo.joblib")


@st.cache_data
def cargar_resultados():
    carpeta = BASE / "modelo"
    return (
        pd.read_csv(carpeta / "predicciones_prueba.csv"),
        pd.read_csv(carpeta / "comparacion_modelos.csv"),
        pd.read_csv(carpeta / "importancia.csv"),
        json.loads((carpeta / "rangos_entrenamiento.json").read_text(encoding="utf-8")),
        json.loads((BASE / "criterio_exito.json").read_text(encoding="utf-8")),
        json.loads((BASE / "textos.json").read_text(encoding="utf-8")),
    )


def num(valor, decimales=2):
    if valor is None or np.isnan(valor):
        return "Sin dato"
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "_").replace(".", ",").replace("_", ".")


def calcular(tabla, umbral):
    real = tabla["real"].to_numpy() == 1
    aviso = tabla["probabilidad"].to_numpy() >= umbral
    vp, fp = int((real & aviso).sum()), int((~real & aviso).sum())
    fn, vn = int((real & ~aviso).sum()), int((~real & ~aviso).sum())
    return {
        "vp": vp, "fp": fp, "fn": fn, "vn": vn,
        "recall": vp / (vp + fn) if vp + fn else np.nan,
        "precision": vp / (vp + fp) if vp + fp else np.nan,
        "avisos": (vp + fp) / len(tabla) * 100,
    }


def estilo(figura, alto):
    figura.update_layout(
        height=alto, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TINTA_2, size=13), separators=",.",
        legend=dict(orientation="h", y=1.14, x=0), hoverlabel=dict(bgcolor="white", font_color=TINTA),
    )
    figura.update_xaxes(gridcolor=GRIS, zeroline=False)
    figura.update_yaxes(gridcolor=GRIS, zeroline=False)
    return figura


def figura_matriz(m):
    valores = np.array([[m["vn"], m["fp"]], [m["fn"], m["vp"]]])
    totales = valores.sum(axis=1, keepdims=True)
    partes = np.divide(valores * 100, totales, out=np.zeros((2, 2)), where=totales > 0)
    texto = [[f"{num(valores[i, j], 0)}<br>({num(partes[i, j], 1)} %)" for j in range(2)] for i in range(2)]
    figura = go.Figure(go.Heatmap(
        z=partes, x=["Sin aviso", "Con aviso"], y=["Sí pagó", "No pagó"], text=texto, texttemplate="%{text}",
        textfont=dict(size=15, color=TINTA), colorscale=[[0, "#f4f8fe"], [1, "#6da7ec"]], zmin=0, zmax=100, showscale=False,
        xgap=2, ygap=2, customdata=texto,
        hovertemplate="Real: %{y}<br>Modelo: %{x}<br>Clientes: %{customdata}<extra></extra>",
    ))
    figura.update_yaxes(autorange="reversed", title="Lo que ocurrió")
    figura.update_xaxes(title="Respuesta del modelo (clientes y % de cada fila)")
    return estilo(figura, 340)


def figura_umbral(tabla, umbral, criterio):
    ejes = np.round(np.arange(0.05, 0.81, 0.01), 2)
    puntos = [calcular(tabla, u) for u in ejes]
    figura = go.Figure()
    for clave, etiqueta, color in [("recall", "Recall", AZUL), ("precision", "Precisión", NARANJA)]:
        figura.add_scatter(
            x=ejes, y=[p[clave] for p in puntos], name=etiqueta, mode="lines", line=dict(color=color, width=2),
            hovertemplate=f"{etiqueta}: %{{y:.2f}}<extra></extra>",
        )
    figura.add_hline(y=criterio["recall_minimo"], line=dict(color=AZUL, width=1, dash="dot"),
                     annotation_text=f"Recall mínimo: {num(criterio['recall_minimo'])}", annotation_position="bottom right")
    figura.add_hline(y=criterio["precision_minima"], line=dict(color=NARANJA, width=1, dash="dot"),
                     annotation_text=f"Precisión mínima: {num(criterio['precision_minima'])}", annotation_position="bottom right")
    figura.add_vline(x=umbral, line=dict(color=TINTA, width=1.5),
                     annotation_text="Umbral activo", annotation_position="bottom right")
    figura.update_layout(hovermode="x unified")
    figura.update_xaxes(title="Umbral de aviso (probabilidad)", tickformat=".2f")
    figura.update_yaxes(title="Valor de la métrica (0 a 1)", range=[0, 1], tickformat=".1f")
    return estilo(figura, 340)


def figura_grupos(tabla, umbral):
    grupos = {"Sin meses de atraso": tabla["MESES_ATRASO"] == 0, "Con atrasos": tabla["MESES_ATRASO"] > 0}
    filas = [(g, int(mascara.sum()), calcular(tabla[mascara], umbral)) for g, mascara in grupos.items() if mascara.any()]
    figura = go.Figure()
    for clave, etiqueta, color in [("recall", "Recall", AZUL), ("precision", "Precisión", NARANJA)]:
        valores = [m[clave] for _, _, m in filas]
        figura.add_bar(
            x=[f"{g}<br>({num(n, 0)} clientes)" for g, n, _ in filas], y=valores, name=etiqueta,
            marker=dict(color=color, cornerradius=4),
            text=[num(v) for v in valores], textposition="outside", textfont=dict(color=TINTA), cliponaxis=False,
            hovertemplate=f"{etiqueta}: %{{y:.2f}}<extra></extra>",
        )
    figura.update_layout(barmode="group", bargap=0.88, bargroupgap=0.08)
    figura.update_xaxes(showgrid=False)
    figura.update_yaxes(title="Valor de la métrica (0 a 1)", range=[0, 1.1], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1])
    return estilo(figura, 340)


def figura_importancia(importancia):
    top = importancia.head(10).iloc[::-1]
    figura = go.Figure(go.Bar(
        x=top["Caída de PR-AUC"], y=top["Variable"], orientation="h", marker=dict(color=AZUL, cornerradius=4),
        width=0.5, hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    figura.update_xaxes(title="Caída de la PR-AUC al desordenar la variable")
    figura.update_yaxes(showgrid=False)
    return estilo(figura, 360)


def predecir(registros, paquete):
    datos = crear_variables(registros)
    probabilidad = paquete["modelo"].predict_proba(datos[paquete["columnas"]])[:, 1]
    return pd.DataFrame({
        "Clase predicha": np.where(probabilidad >= paquete["umbral"], "Podría no pagar", "Pagaría"),
        "Probabilidad estimada": probabilidad,
        "Meses con atraso": datos["MESES_ATRASO"].to_numpy(),
    })


def mostrar_errores(errores):
    st.error("No se calculó la predicción. Corrige estos datos e inténtalo de nuevo:")
    st.markdown("\n".join(f"- {e}" for e in errores[:15]))
    if len(errores) > 15:
        st.caption(f"Hay {len(errores) - 15} errores más. Corrige estos primero.")


def advertir(fuera, sin_atraso, recall_sin_atraso):
    if fuera:
        st.warning("Datos fuera de lo visto en el entrenamiento; la predicción es menos confiable: "
                   + ", ".join(nombre(c) for c in fuera) + ".")
    if sin_atraso:
        st.warning("Este cliente no tiene meses de atraso. En la prueba, el modelo detectó solo "
                   f"{num(recall_sin_atraso * 100, 0)} de cada 100 incumplimientos de este grupo. "
                   "Que no haya aviso no asegura que pagará.")


def cargar_ejemplo():
    for columna, valor in EJEMPLO.items():
        st.session_state[f"campo_{columna}"] = valor


def limpiar_formulario():
    for columna in FINANCIERAS:
        st.session_state[f"campo_{columna}"] = None


paquete = cargar_modelo()
pruebas, comparacion, importancia, rangos, criterio, textos = cargar_resultados()
oficial = calcular(pruebas, paquete["umbral"])
recall_sin_atraso = calcular(pruebas[pruebas["MESES_ATRASO"] == 0], paquete["umbral"])["recall"]

st.title("¿Qué clientes podrían no pagar su tarjeta el próximo mes?")
st.markdown(
    "Dashboard para el **jefe de cobranza**, como apoyo para decidir a quién contactar antes de que se atrase. "
    "Usa datos de clientes de tarjetas de crédito de Taiwán, de abril a septiembre de 2005."
)

cumple = oficial["recall"] >= criterio["recall_minimo"] and oficial["precision"] >= criterio["precision_minima"]
if cumple:
    st.success("El modelo cumple el criterio de éxito en la prueba.")
else:
    st.warning(
        f"**El modelo no cumple el criterio de éxito.** En la prueba, con los {num(len(pruebas), 0)} clientes y el umbral "
        f"elegido ({num(paquete['umbral'], 4)}), obtuvo un recall de {num(oficial['recall'])} "
        f"(mínimo {num(criterio['recall_minimo'])}) y una precisión de {num(oficial['precision'])} "
        f"(mínimo {num(criterio['precision_minima'])}). No debe usarse para decisiones automáticas."
    )

pagina = st.segmented_control(
    "Sección", ["Resultados", "Evaluar clientes", "Modelo y límites"], default="Resultados",
    label_visibility="collapsed", key="pagina",
) or "Resultados"

if pagina == "Resultados":
    st.subheader("Explorar los resultados de la prueba")
    c1, c2, c3, c4 = st.columns([1.2, 1, 1.2, 1.6])
    atraso = c1.selectbox("Historial de atrasos", ["Todos", "Sin meses de atraso", "Con atrasos"], key="f_atraso")
    sexo = c2.selectbox("Sexo", ["Todos", "Hombres", "Mujeres"], key="f_sexo")
    edades = c3.slider("Edad (años)", int(pruebas["AGE"].min()), int(pruebas["AGE"].max()),
                       (int(pruebas["AGE"].min()), int(pruebas["AGE"].max())), key="f_edad")
    usar_oficial = c4.checkbox(f"Usar el umbral elegido ({num(paquete['umbral'], 4)})", value=True, key="f_oficial")
    umbral_libre = c4.slider("Umbral para explorar", 0.05, 0.80, 0.20, 0.01, disabled=usar_oficial, key="f_umbral",
                             help="Si lo bajas, habrá más avisos. No cambia el modelo ni la evaluación de clientes nuevos.")
    umbral = paquete["umbral"] if usar_oficial else umbral_libre

    filtro = pruebas["AGE"].between(*edades)
    if atraso != "Todos":
        filtro &= (pruebas["MESES_ATRASO"] > 0) == (atraso == "Con atrasos")
    if sexo != "Todos":
        filtro &= pruebas["SEX"] == (1 if sexo == "Hombres" else 2)
    seleccion = pruebas[filtro]

    st.caption(
        f"Selección activa: {num(len(seleccion), 0)} de {num(len(pruebas), 0)} clientes de prueba · Atrasos: {atraso} · "
        f"Sexo: {sexo} · Edad: {edades[0]} a {edades[1]} años · Umbral: {num(umbral, 4 if usar_oficial else 2)}. "
        "Los indicadores y gráficos de esta sección usan esta selección."
    )

    if seleccion.empty:
        st.info("No hay clientes con esta combinación de filtros. Amplía el rango de edad o elige «Todos».")
    else:
        if len(seleccion) < 100:
            st.info("Hay menos de 100 clientes en esta selección. Los resultados pueden variar mucho.")
        m = calcular(seleccion, umbral)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Recall", num(m["recall"]), help="De los clientes que no pagaron, proporción que el modelo detectó.")
        k2.metric("Precisión", num(m["precision"]), help="De los avisos, proporción que era correcta.")
        k3.metric("Avisos por cada 100 clientes", num(m["avisos"], 0))
        k4.metric("No pagaron (%)", f"{num(seleccion['real'].mean() * 100, 1)} %")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Aciertos y errores (matriz de confusión)**")
            st.plotly_chart(figura_matriz(m), width="stretch", key="g_matriz")
            st.caption(f"El modelo avisó de {num(m['vp'], 0)} clientes que no pagaron y no detectó a {num(m['fn'], 0)}. "
                       f"También avisó de {num(m['fp'], 0)} que sí pagaron.")
        with g2:
            st.markdown("**Recall y precisión según el umbral**")
            st.plotly_chart(figura_umbral(seleccion, umbral, criterio), width="stretch", key="g_umbral")
            st.caption("Con un umbral más bajo se detecta a más clientes que no pagarán, pero suele haber más avisos "
                       "equivocados. Mover el umbral sirve para explorar; no se usó para elegir el modelo.")

        st.markdown("**Desempeño según el historial de atrasos**")
        st.plotly_chart(figura_grupos(seleccion, umbral), width="stretch", key="g_grupos")
        st.caption("«Con atrasos» significa al menos un mes con código 1 o mayor entre abril y septiembre de 2005. "
                   "Los gráficos describen la prueba y no muestran causas.")

    if textos["hallazgo"].strip() and textos["implicacion"].strip():
        st.subheader("Hallazgo e implicación para la decisión")
        st.caption("Se basa en todos los clientes de prueba y el umbral elegido; no cambia con los filtros.")
        st.markdown(f"**Hallazgo:** {textos['hallazgo']}")
        st.markdown(f"**Implicación:** {textos['implicacion']}")

elif pagina == "Evaluar clientes":
    st.subheader("Evaluar clientes nuevos")
    st.markdown(
        f"La predicción usa el umbral elegido (**{num(paquete['umbral'], 4)}**), no el que se mueve en Resultados. "
        "Los montos van en dólares taiwaneses (NT$), como números enteros. No ingreses nombres ni datos personales."
    )
    modo = st.radio("¿Cómo quieres ingresar los datos?", ["Formulario", "Archivo CSV"], horizontal=True, key="modo")

    if modo == "Formulario":
        b1, b2, _ = st.columns([1.3, 1, 4])
        b1.button("Cargar ejemplo ficticio", on_click=cargar_ejemplo, key="b_ejemplo")
        b2.button("Limpiar", on_click=limpiar_formulario, key="b_limpiar")
        with st.form("formulario"):
            valores = {"LIMIT_BAL": st.number_input(ETIQUETAS["LIMIT_BAL"], value=None, step=1, format="%d",
                                                    placeholder="Ej.: 50000", key="campo_LIMIT_BAL")}
            st.caption("Los montos facturados pueden ser negativos si el cliente tiene saldo a favor.")
            for mes, estado, factura, pago in zip(MESES, ESTADOS, FACTURAS, PAGOS):
                f1, f2, f3 = st.columns(3)
                valores[estado] = f1.selectbox(ETIQUETAS[estado], list(CODIGOS_ESTADO), index=None,
                                               format_func=CODIGOS_ESTADO.get, placeholder="Elige un código",
                                               key=f"campo_{estado}")
                valores[factura] = f2.number_input(ETIQUETAS[factura], value=None, step=1, format="%d",
                                                   placeholder="Monto", key=f"campo_{factura}")
                valores[pago] = f3.number_input(ETIQUETAS[pago], value=None, step=1, format="%d",
                                                placeholder="Monto", key=f"campo_{pago}")
            enviado = st.form_submit_button("Evaluar cliente", type="primary")

        if enviado:
            registros, errores = validar_registros(pd.DataFrame([valores], dtype=object))
            if errores:
                mostrar_errores(errores)
            else:
                fila = predecir(registros, paquete).iloc[0]
                r1, r2 = st.columns(2)
                r1.metric("Clase predicha", fila["Clase predicha"])
                r2.metric("Probabilidad estimada de no pagar", f"{num(fila['Probabilidad estimada'] * 100, 1)} %")
                st.caption(f"El modelo avisa desde {num(paquete['umbral'] * 100, 1)} %. Es una estimación y puede equivocarse.")
                advertir(fuera_de_rango(registros, rangos)[0], fila["Meses con atraso"] == 0, recall_sin_atraso)

    else:
        st.markdown(f"El archivo necesita 19 columnas, una fila por cliente y como máximo {MAX_REGISTROS} filas. "
                    "Puede estar separado por comas o por punto y coma.")
        st.download_button("Descargar plantilla con un ejemplo", pd.DataFrame([EJEMPLO]).to_csv(index=False),
                           "plantilla_clientes.csv", "text/csv", key="b_plantilla")
        with st.expander("Ver qué significa cada columna"):
            st.dataframe(pd.DataFrame({"Columna": FINANCIERAS, "Descripción": [ETIQUETAS[c] for c in FINANCIERAS]}),
                         hide_index=True, width="stretch")
            st.caption("Códigos de estado de pago: " + " · ".join(CODIGOS_ESTADO.values()))
        archivo = st.file_uploader("Sube el archivo CSV", type="csv", key="archivo")
        if archivo is not None:
            tabla, errores = leer_csv(archivo.getvalue())
            if not errores:
                registros, errores = validar_registros(tabla)
            if errores:
                mostrar_errores(errores)
            else:
                salida = predecir(registros, paquete)
                fuera = fuera_de_rango(registros, rangos)
                salida.insert(0, "Registro", range(1, len(salida) + 1))
                salida["Probabilidad estimada"] = (salida["Probabilidad estimada"] * 100).round(1)
                salida["Fuera del rango de entrenamiento"] = [", ".join(f) or "Ninguna" for f in fuera]
                salida = salida.rename(columns={"Probabilidad estimada": "Probabilidad de no pagar (%)"})
                st.success(f"Registros evaluados: {len(salida)}.")
                st.dataframe(salida, hide_index=True, width="stretch")
                advertir([], (salida["Meses con atraso"] == 0).any() and len(salida) == 1, recall_sin_atraso)
                if len(salida) > 1 and (salida["Meses con atraso"] == 0).any():
                    st.warning("En los registros sin meses de atraso, el modelo detectó en la prueba solo "
                               f"{num(recall_sin_atraso * 100, 0)} de cada 100 incumplimientos. "
                               "Que no haya aviso no asegura que pagarán.")

else:
    st.subheader("Modelo y límites")
    st.markdown("Los resultados de esta sección usan **todos los clientes de prueba** y no cambian con los filtros.")
    st.markdown("**Comparación de modelos en la prueba**")
    tabla = comparacion.copy()
    tabla["Modelo"] = tabla["Modelo"].where(tabla["Modelo"] != paquete["nombre"], tabla["Modelo"] + " (elegido)")
    for columna in tabla.columns.drop("Modelo"):
        tabla[columna] = tabla[columna].map(lambda v: num(v, 4))
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.caption("Recall, precisión y F1 corresponden a los clientes que no pagaron. Todas las métricas van de 0 a 1 y más alto "
               "es mejor, salvo el umbral. El modelo se eligió con validación cruzada en entrenamiento, no con esta tabla.")

    st.markdown("**Variables que más influyen en el modelo**")
    st.plotly_chart(figura_importancia(importancia), width="stretch", key="g_importancia")
    st.caption("`PAY_0` es el estado de pago de septiembre. Influir en la predicción no significa causar el incumplimiento. "
               "Algunas variables miden cosas parecidas y pueden repartirse la importancia.")
    st.markdown(
        "- `MESES_ATRASO`: cantidad de meses con atraso.\n"
        "- `ATRASO_MAXIMO`: código de atraso más alto.\n"
        "- `USO_CUPO`: deuda de septiembre dividida por el cupo.\n"
        "- `PROPORCION_PAGADA`: pagos de mayo a septiembre divididos por lo facturado de abril a agosto.\n"
        "- `CAMBIO_DEUDA`: deuda de septiembre menos la de abril, dividida por el cupo."
    )

    st.markdown("**Límites**")
    st.markdown(
        "- Los datos son de Taiwán en 2005. Hay que validar el modelo con datos recientes antes de usarlo en otro lugar.\n"
        "- UCI no explica los códigos -2 y 0 de los estados de pago, que son muy frecuentes.\n"
        f"- Entre los clientes sin atrasos, el modelo detectó {num(recall_sin_atraso * 100, 0)} de cada 100 incumplimientos.\n"
        "- Los datos no muestran si contactar a un cliente cambia su pago.\n"
        "- El modelo no usa sexo, edad, educación ni estado civil, pero sus resultados pueden variar entre grupos."
    )

    st.markdown("**Fuente de los datos**")
    st.markdown(
        f"Yeh, I. (2009). [Default of Credit Card Clients]({URL_UCI}). UCI Machine Learning Repository. "
        "DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licencia CC BY 4.0. Se usó una muestra estratificada "
        "del 80 % (24.000 registros, semilla 14) y se transformaron los datos."
    )
