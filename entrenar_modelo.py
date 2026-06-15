"""Entrena el modelo Random Forest y lo guarda como modelo_final.pkl"""
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("../datasets/produccion_agropecuaria_ecuador.csv")
df = df.dropna(subset=['rendimiento_t_ha'])

num = ['area_ha', 'altitud_m', 'precipitacion_anual_mm', 'temperatura_promedio_c',
       'ph_suelo', 'humedad_suelo_pct', 'fertilizante_kg_ha']
cat = ['provincia', 'cultivo', 'riego', 'semilla_certificada', 'enfermedad']

X = df[num + cat]
y = df['rendimiento_t_ha']

prep = ColumnTransformer([
    ('num', Pipeline([('i', SimpleImputer(strategy='median')),
                      ('s', StandardScaler())]), num),
    ('cat', Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                      ('o', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat)
])

modelo = Pipeline([
    ('prep', prep),
    ('reg', RandomForestRegressor(n_estimators=80, max_depth=15, random_state=42, n_jobs=-1))
])

modelo.fit(X, y)
joblib.dump(modelo, 'modelo_final.pkl')
print(f"OK. R² = {modelo.score(X, y):.3f}")
