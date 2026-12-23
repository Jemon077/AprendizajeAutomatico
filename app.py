"""Laboratorio de planificación ERP y SCM. Ejecutar con streamlit run app.py."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RUTA = Path(__file__).resolve().with_name("modelos_erp.joblib")
TODAS = "Todas las regiones"
MODOS = "Todas las modalidades"
VERDE, AZUL, NARANJA, GRIS = "#078578", "#3975BA", "#D36B30", "#8699AD"
MESES = ("Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic")


def numero(x, dec=2):
    """Formato español sin depender del locale del servidor."""
    return f"{x:,.{dec}f}".translate(str.maketrans({",": ".", ".": ","}))


@st.cache_resource(show_spinner=False)
def cargar(ruta, cambio):
    # El archivo local se crea en el notebook. No se admiten archivos del visitante.
    datos = joblib.load(ruta)
    if datos.get("formato") != 1 or len(datos["modelos"]) != 3:
        raise ValueError("Formato de modelos incompatible")
    return datos


def filtrar(tabla, region):
    if region == TODAS:
        return tabla.copy()
    return tabla.loc[tabla.region.eq(region)].copy()


def simular(datos, region, horizonte, pedidos_pct, ajuste_pct):
    """Inferencia directa para cada región y horizonte. No modifica la caché."""
    x = filtrar(datos["entradas"], region)
    x = x.loc[x.h <= horizonte].copy()
    entradas = x[datos["variables"]].copy()
    editadas = entradas.copy()
    editadas["pedidos3"] = entradas["pedidos3"] * (1 + pedidos_pct/100)
    salidas = []
    for nombre, modelo in datos["modelos"].items():
        f = x[["region","mes","h"]].copy()
        f["modelo"] = nombre
        f["base"] = np.maximum(0, modelo.predict(entradas))
        f["simulado"] = np.maximum(0, modelo.predict(editadas))
        f["plan"] = f["simulado"] * (1 + ajuste_pct/100)
        f["pedidos_promedio"] = editadas["pedidos3"]
        f["pedidos_pct"] = pedidos_pct
        f["ajuste_pct"] = ajuste_pct
        salidas.append(f)
    return pd.concat(salidas, ignore_index=True)


def evaluar(datos, region):
    """Medir errores por región y mes antes de cualquier consolidación."""
    p = filtrar(datos["prueba"],region)
    filas = []
    for nombre, g in p.groupby("modelo"):
        error = g.pred-g.real
        filas.append({"Método":nombre, "MAE":error.abs().mean(),
                      "RMSE":np.sqrt((error**2).mean()),
                      "WAPE (%)":100*error.abs().sum()/g.real.sum(),
                      "Sesgo (%)":100*error.sum()/g.real.sum(),
                      "R²":1-(error**2).sum()/((g.real-g.real.mean())**2).sum()})
    return pd.DataFrame(filas).sort_values("WAPE (%)"), p


def despachos(datos, region, modalidad, dias):
    f = filtrar(datos["logistica"],region)
    if modalidad != MODOS:
        f = f[f.modalidad.eq(modalidad)]
    dist = f.groupby("dias").pedidos.sum().reindex(range(8),fill_value=0)
    total = int(dist.sum())
    if total == 0:
        raise ValueError("La selección no contiene órdenes.")
    fuera = int(dist[dist.index > dias].sum())
    p90 = int(dist.cumsum().ge(.9 * total).idxmax())
    media = np.average(dist.index, weights=dist.to_numpy())
    return dist, total, fuera, media, p90


def descargar(tabla, etiqueta, archivo):
    csv = tabla.to_csv(index=False,sep=";",decimal=",",float_format="%.4f").encode("utf-8-sig")
    st.download_button(etiqueta,data=csv,file_name=archivo,mime="text/csv")


def grafico(fig, alto=340, eje="Ventas (u. m.)"):
    fig.update_layout(height=alto, margin=dict(t=15,l=5,r=8,b=5),
                      legend=dict(orientation="h",x=0,y=-.2),
                      hovermode="x unified", separators=",.", dragmode=False,
                      yaxis_title=eje, font=dict(size=13))
    fig.update_yaxes(rangemode="tozero",gridcolor="rgba(128,144,166,.18)",tickformat=",.0f")
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False},theme=None)


def tabla_numerica(df):
    df = df.copy()
    for c in df.select_dtypes(include="number"):
        df[c] = df[c].map(lambda x: numero(x))
    st.dataframe(df,hide_index=True,use_container_width=True)


def panel_ventas(datos, region, modelo):
    st.subheader("Plan de ventas · Primer trimestre de 2019")
    st.caption("Simulación histórica al cierre de diciembre de 2018. Importes en unidades monetarias (u. m.).")
    with st.container(border=True):
        a,b,c = st.columns([1,1.4,1.4])
        h = a.selectbox("Horizonte en meses",[1,2,3],index=2,key="h")
        demanda = b.slider("Cambio en pedidos recientes (%)",-30,30,0,5,key="demanda",
                           help="Altera el promedio mensual de pedidos de octubre a diciembre de 2018. Se mantienen las demás entradas.")
        ajuste = c.slider("Ajuste comercial (%)",-30,30,0,5,key="ajuste",
                          help="Se aplica al resultado del modelo para construir el presupuesto.")
        st.caption("El primer ajuste cambia una entrada del modelo. El segundo modifica el presupuesto después de predecir.")
    resultados = simular(datos, region, h, demanda, ajuste)
    vista = resultados.loc[resultados.modelo==modelo]
    mensual = vista.groupby("mes")[["base","simulado","plan"]].sum()
    total = mensual.sum()
    variacion = total.plan-total.base
    a,b,c = st.columns(3)
    a.metric("Pronóstico original",numero(total.base))
    b.metric("Con pedidos simulados",numero(total.simulado))
    c.metric("Plan comercial",numero(total.plan),delta=numero(variacion)+" u. m. vs. original",delta_color="off")
    if demanda and np.allclose(vista.base,vista.simulado):
        st.info("Esta variación de pedidos no cambió la predicción. Puede ocurrir cuando los valores permanecen en las mismas hojas del bosque.")
    st.markdown("#### Ventas observadas y plan mensual")
    historia = filtrar(datos["ventas"],region).groupby("mes").real.sum().tail(12)
    etiquetas = [f"{MESES[i]} 18" for i in range(12)]+[f"{MESES[i]} 19" for i in range(h)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=etiquetas[:12],y=historia.values,name="Observado",marker_color=AZUL,
                         hovertemplate="%{y:,.2f} u. m.<extra>Observado</extra>"))
    fig.add_trace(go.Bar(x=etiquetas[12:],y=mensual.plan,name="Plan",marker_color=VERDE,
                         hovertemplate="%{y:,.2f} u. m.<extra>Plan</extra>"))
    fig.add_trace(go.Scatter(x=etiquetas[12:],y=mensual.base,mode="markers",
                             marker=dict(color=NARANJA,symbol="diamond",size=10),name="Pronóstico original",
                             hovertemplate="%{y:,.2f} u. m.<extra>Original</extra>"))
    fig.update_layout(bargap=.28)
    fig.update_xaxes(type="category",categoryorder="array",categoryarray=etiquetas,tickangle=-35)
    grafico(fig,360)
    st.caption("Las barras verdes corresponden a meses sin ventas observadas en el archivo. La variación de pedidos es una prueba de sensibilidad, sin interpretación causal.")
    izq,der = st.columns([1.12,1])
    with izq:
        st.markdown("#### Detalle mensual")
        tabla_numerica(mensual.reset_index().rename(columns={"mes":"Mes","base":"Original",
                           "simulado":"Simulado","plan":"Plan"}))
    with der:
        st.markdown("#### Total por modelo")
        comp = resultados.groupby("modelo",as_index=False)[["base","plan"]].sum()
        tabla_numerica(comp.rename(columns={"modelo":"Modelo","base":"Original","plan":"Plan"}))
    st.caption("La descarga contiene los tres modelos y el desglose regional, con los dos ajustes aplicados.")
    descargar(resultados,"Descargar simulación en CSV","plan_2019.csv")
    with st.expander("Cómo interpretar el escenario"):
        st.write("El escenario modifica el promedio de pedidos de los tres últimos meses de 2018. "
                 "Cada región usa sus propios antecedentes. No se cambian las ventas históricas ni se entrena de nuevo.")
        st.write("El plan multiplica la predicción simulada por (1 + ajuste comercial / 100). "
                 "Para restaurar el pronóstico original, deja ambos controles en cero. Unidades monetarias y cantidades físicas son medidas diferentes.")
        st.write("La separación entre modelos refleja distintas estimaciones y no constituye un intervalo de confianza.")

def panel_prueba(datos, region, modelo):
    st.subheader("Desempeño fuera de muestra · 2018")
    st.caption("Se simularon cuatro cierres trimestrales. Los ajustes comerciales y de pedidos no afectan esta evaluación.")
    tabla, p = evaluar(datos, region)
    elegido = tabla.loc[tabla["Método"]==modelo].iloc[0]
    filas = p.loc[p.modelo==modelo]
    a,b,c = st.columns(3)
    a.metric("WAPE",numero(elegido["WAPE (%)"])+" %")
    b.metric("Error absoluto medio",numero(elegido["MAE"])+" u. m.")
    c.metric("Sesgo",numero(elegido["Sesgo (%)"])+" %")
    mensual = filas.groupby("mes")[["real","pred"]].sum()
    fig = go.Figure()
    for variable,color,etq,trazo in [("real",AZUL,"Observado","solid"),("pred",VERDE,modelo,"dash")]:
        fig.add_trace(go.Scatter(x=list(MESES),y=mensual[variable],mode="lines+markers",
                                 name=etq,line=dict(color=color,width=3,dash=trazo),
                                 hovertemplate="%{y:,.2f} u. m.<extra>"+etq+"</extra>"))
    grafico(fig)
    if region == TODAS:
        st.caption("La gráfica suma las cuatro regiones. La tabla mide 48 errores individuales antes de consolidar, para evitar que se compensen.")
    else:
        st.caption("La tabla mide los 12 meses de la región seleccionada.")
    st.markdown("#### Modelos y referencias históricas")
    tabla_numerica(tabla)
    st.write("El WAPE mide el error absoluto acumulado por cada 100 u. m. observadas. "
             "Un sesgo negativo indica subestimación. Los errores MAE y RMSE se expresan en u. m.")
    st.info("El bosque aleatorio se eligió con la validación de 2017 para toda la red. "
            "La red neuronal obtuvo el WAPE regional más bajo en la prueba global de 2018. "
            "El orden puede cambiar al seleccionar una región.")
    with st.expander("Ver validación global y parámetros de entrenamiento"):
        cv = pd.DataFrame(list(datos["validacion"].items()),columns=["Método","WAPE 2017 (%)"])
        tabla_numerica(cv.sort_values("WAPE 2017 (%)"))
        st.write("Parámetros ajustados para "+modelo)
        st.json(datos["parametros"][modelo])
        st.write("El entrenamiento utiliza etiquetas disponibles hasta cada cierre. Los datos de prueba de un trimestre solo entran en ajustes posteriores.")
    descargar(p,"Descargar prueba en CSV","evaluacion_2018.csv")


def panel_logistica(datos, region):
    st.subheader("Tiempos de despacho · Órdenes de 2015 a 2018")
    st.caption("Desde el registro del pedido hasta su envío. Las fechas de entrega al cliente y los plazos contractuales no figuran en el archivo.")
    with st.container(border=True):
        a,b,c = st.columns([1.3,1,1])
        modos = [MODOS]+sorted(datos["logistica"].modalidad.unique())
        modo = a.selectbox("Modalidad de envío",modos,key="modo")
        dias = b.slider("Plazo en días calendario",0,7,4,key="dias")
        volumen = c.number_input("Pedidos previstos",min_value=1,max_value=1000000,value=100,step=1,key="volumen")
    dist, n, fuera, media, p90 = despachos(datos,region,modo,dias)
    a,b,c,d = st.columns(4)
    a.metric("Pedidos históricos",numero(n,0))
    b.metric("Tiempo medio",numero(media)+" días")
    c.metric("Percentil 90",str(p90)+" días")
    d.metric("Por encima del plazo",numero(100*fuera/n)+" %")
    st.markdown(f"**{numero(fuera,0)} de {numero(n,0)} pedidos** tardaron más de {dias} días. "
                f"Con la misma proporción histórica, alrededor de **{numero(round(volumen*fuera/n),0)} "
                f"de {numero(volumen,0)} pedidos** superarían el plazo.")
    fig = go.Figure()
    for ok,color,label in [(True,VERDE,"Dentro del plazo"),(False,NARANJA,"Superan el plazo")]:
        seleccion = dist[(dist.index<=dias)==ok]
        if not seleccion.empty and seleccion.sum()>0:
            fig.add_trace(go.Bar(x=seleccion.index,y=seleccion.to_numpy(),name=label,marker_color=color,
                                 text=seleccion.map(lambda v:numero(v,0) if v else ""),textposition="outside",
                                 hovertemplate="%{y:,.0f} pedidos<extra>"+label+"</extra>"))
    fig.update_xaxes(title_text="Días hasta el despacho",tickmode="linear",dtick=1,range=[-.55,7.55])
    fig.update_yaxes(range=[0,1.18*dist.max()])
    fig.update_layout(bargap=.34)
    grafico(fig,350,"Número de pedidos")
    st.caption("El percentil 90 es el menor plazo que cubre al menos el 90 % de los pedidos observados. "
               "El volumen proyectado usa la proporción histórica y no predice retrasos individuales.")
    descarga = dist.rename("pedidos").reset_index()
    descarga["region"], descarga["modalidad"], descarga["plazo"] = region, modo, dias
    descarga["supera"] = descarga.dias > dias
    descarga["%_historico"] = descarga.pedidos*100/n
    descarga["pedidos_estimados"] = descarga.pedidos*volumen/n
    descargar(descarga,"Descargar distribución en CSV","despachos.csv")


def main():
    st.set_page_config(page_title="Superstore · Planificación ERP y SCM",page_icon="📊",layout="wide")
    if not RUTA.is_file():
        st.error("Falta modelos_erp.joblib. Coloca el archivo entregado junto a app.py y vuelve a iniciar.")
        st.stop()
    try:
        datos = cargar(str(RUTA),RUTA.stat().st_mtime_ns)
    except Exception as exc:
        st.error("No se pudo leer el modelo. Revisa el archivo y las versiones de requirements.txt.")
        st.caption(type(exc).__name__)
        st.stop()
    st.caption("RETAIL SUPERSTORE  /  ERP Y SCM")
    st.title("Planificación de ventas y despachos")
    vista = st.radio("Módulo",["Pronóstico","Evaluación","Logística"],horizontal=True,
                     label_visibility="collapsed",key="vista")
    with st.sidebar:
        st.header("Selección")
        region = st.selectbox("Región",[TODAS]+datos["regiones"],key="region")
        nombres = list(datos["modelos"])
        modelo = st.selectbox("Modelo de ventas",nombres,index=nombres.index(datos["elegido"]),
                              disabled=vista=="Logística",key="modelo",
                              help="El bosque se seleccionó con los datos de validación de 2017.")
        st.divider()
        st.markdown("**Cobertura de los datos**")
        st.write("9.800 líneas · 4.922 pedidos")
        st.write("Enero de 2015 a diciembre de 2018")
        st.caption("Las regiones son áreas comerciales. El archivo no identifica tiendas físicas ni cantidades en inventario.")
        st.markdown("[Fuente de datos en Kaggle](https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting)")
    if vista=="Pronóstico":
        panel_ventas(datos,region,modelo)
    elif vista=="Evaluación":
        panel_prueba(datos,region,modelo)
    else:
        panel_logistica(datos,region)


if __name__ == "__main__":
    main()

