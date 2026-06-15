# 🌾 App Streamlit — Predicción de Rendimiento Agrícola

**UTMACH** · Carrera de Agropecuaria · Análisis y Modelización de Datos 2026-1

Plantilla funcional del **proyecto integrador final** del curso. Predice el rendimiento (t/ha) de una finca agropecuaria en Ecuador.

## 📦 Contenido

```
proyecto_streamlit/
├── app.py                  ← App Streamlit principal
├── modelo_final.pkl        ← Modelo Random Forest entrenado (R² = 0.87)
├── entrenar_modelo.py      ← Script para reentrenar el modelo
├── requirements.txt        ← Dependencias para Streamlit Cloud
└── README.md               ← Este archivo
```

## 🚀 Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

La app se abre en `http://localhost:8501`.

## ☁️ Despliegue en Streamlit Cloud

1. Sube esta carpeta a un repositorio **público** en GitHub.
2. Ve a [share.streamlit.io](https://share.streamlit.io).
3. Conecta con tu cuenta de GitHub.
4. Crea nueva app y selecciona el repo + `app.py`.
5. URL pública lista en ~2 minutos.

## 🔧 Reentrenar el modelo

Si modificas el dataset:

```bash
python entrenar_modelo.py
```

Esto regenera `modelo_final.pkl`.

## 📊 Modelo

- **Algoritmo:** Random Forest Regressor
- **Hiperparámetros:** n_estimators=80, max_depth=15
- **R² entrenamiento:** 0.87
- **Variables:** 12 (7 numéricas + 5 categóricas)
- **Target:** rendimiento_t_ha

## 📝 Personalización

Para adaptarla a tu dataset grupal:
1. Reemplaza el CSV en `../datasets/`.
2. Ajusta las columnas `num` y `cat` en `entrenar_modelo.py`.
3. Modifica los widgets en `app.py` según tus variables.
4. Re-entrena con `python entrenar_modelo.py`.
