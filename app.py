"""
App Streamlit — Predicción de Rendimiento Agrícola
UTMACH · Carrera de Agropecuaria · Análisis y Modelización de Datos
"""
import streamlit as st
import pandas as pd
import joblib

# ====== Configuración ======
st.set_page_config(
    page_title="Predicción de Rendimiento Agrícola",
    page_icon="🌾",
    layout="wide"
)

# ====== Cargar modelo (cacheado) ======
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_final.pkl")

modelo = cargar_modelo()

# ====== Cabecera ======
st.title("🌾 Predicción de Rendimiento Agrícola")
st.markdown("**UTMACH** · Carrera de Agropecuaria · Análisis y Modelización de Datos")
st.markdown("---")
st.markdown(
    "Esta aplicación predice el **rendimiento esperado (t/ha)** de un cultivo "
    "agropecuario en Ecuador a partir de variables productivas y agroclimáticas. "
    "El modelo es un Random Forest entrenado con 2000 fincas reales."
)

# ====== Inputs en dos columnas ======
col1, col2 = st.columns(2)

with col1:
    st.subheader("📍 Ubicación y cultivo")
    provincia = st.selectbox("Provincia",
        ['Guayas', 'Manabí', 'El Oro', 'Los Ríos', 'Esmeraldas', 'Loja', 'Pichincha'])
    cultivo = st.selectbox("Cultivo",
        ['arroz', 'banano', 'cacao', 'café', 'palma_aceitera', 'maíz'])
    riego = st.selectbox("Tipo de riego", ['tecnificado', 'manual', 'secano'])
    semilla = st.radio("¿Semilla certificada?", ['sí', 'no'], horizontal=True)
    enfermedad = st.selectbox("Nivel de enfermedad",
        ['ninguna', 'leve', 'moderada', 'severa'])
    area = st.number_input("Área (ha)", min_value=0.5, max_value=200.0, value=5.0, step=0.5)

with col2:
    st.subheader("🌦️ Condiciones agroclimáticas")
    altitud = st.slider("Altitud (m)", 0, 4000, 200, step=50)
    lluvia = st.slider("Precipitación anual (mm)", 200, 4000, 1500, step=50)
    temp = st.slider("Temperatura promedio (°C)", 8.0, 32.0, 24.0, step=0.5)
    ph = st.slider("pH del suelo", 4.0, 8.5, 6.5, step=0.1)
    humedad = st.slider("Humedad del suelo (%)", 10, 90, 45)
    fertil = st.slider("Fertilizante (kg/ha)", 0, 500, 180, step=10)

st.markdown("---")

# ====== Botón de predicción ======
if st.button("🔍 Predecir rendimiento", type="primary", use_container_width=True):
    entrada = pd.DataFrame([{
        'area_ha': area,
        'altitud_m': altitud,
        'precipitacion_anual_mm': lluvia,
        'temperatura_promedio_c': temp,
        'ph_suelo': ph,
        'humedad_suelo_pct': humedad,
        'fertilizante_kg_ha': fertil,
        'provincia': provincia,
        'cultivo': cultivo,
        'riego': riego,
        'semilla_certificada': semilla,
        'enfermedad': enfermedad,
    }])

    rendimiento = modelo.predict(entrada)[0]
    produccion_total = rendimiento * area

    st.success("✅ Predicción generada")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rendimiento estimado", f"{rendimiento:.2f} t/ha")
    c2.metric("Área cultivada", f"{area:.1f} ha")
    c3.metric("Producción total", f"{produccion_total:.1f} t")

    # Recomendaciones técnicas
    st.subheader("📋 Recomendaciones técnicas")
    recs = []
    if ph < 6.0:
        recs.append("⚠️ **pH ácido** ({:.1f}). Considere encalado con CaCO₃.".format(ph))
    elif ph > 7.5:
        recs.append("⚠️ **pH alcalino** ({:.1f}). Considere acidificantes (azufre).".format(ph))
    if humedad < 30:
        recs.append("⚠️ **Humedad baja** ({}%). Considere riego suplementario.".format(humedad))
    if semilla == 'no':
        recs.append("💡 **Sin semilla certificada.** Usar semilla certificada puede incrementar el rendimiento 10-15%.")
    if riego == 'secano' and lluvia < 1000:
        recs.append("⚠️ **Riego secano con baja precipitación** ({} mm). Riesgo alto de estrés hídrico.".format(lluvia))
    if enfermedad in ['moderada', 'severa']:
        recs.append("🚨 **Enfermedad {}.** Implementar plan fitosanitario urgente.".format(enfermedad))
    if fertil < 50:
        recs.append("💡 **Fertilización baja** ({} kg/ha). Análisis de suelo recomendado.".format(fertil))

    if recs:
        for r in recs:
            st.markdown(r)
    else:
        st.info("✅ Las condiciones ingresadas son adecuadas para el cultivo seleccionado.")

st.markdown("---")
st.caption(
    "📊 Modelo: Random Forest (80 árboles, profundidad máx. 15) entrenado con 2000 fincas. "
    "Uso académico — UTMACH 2026-1."
)
