# -*- coding: utf-8 -*-
"""
Pipeline corregido: filtro por rangos normativos de UMA.

CORRECCIÓN DEL ERROR DETECTADO (2026-07-07):
En 2_train_model.ipynb, el límite INFERIOR de monto estaba definido por
(año, clase de vivienda 1-6) pero la función lo consultaba con la clave de
ENTIDAD (cve_ent, 1-32):

    limits.get((row['año'], row['cve_ent']), float('-inf'))   # INCORRECTO

Con ello, el límite inferior solo se aplicaba a los registros de las
entidades 1 a 6 (Aguascalientes a Colima) usando umbrales que en realidad
corresponden a clases de vivienda, y para las 26 entidades restantes no se
aplicaba ningún límite inferior. Aquí ambos límites (inferior y superior)
se consultan con (año, vivienda_valor), que es la semántica correcta de los
diccionarios de límites.

El script parte de sniiv_2013_2025_clean.csv (2 620 707 registros, salida
del cuaderno 1 tras dropna, filtro de modalidad, truncamiento por
percentiles e Isolation Forest) y reproduce después el pipeline del
cuaderno 4 (partición 80/20 no estratificada, random_state=42) para
regenerar la Tabla 2 (métricas entrenamiento/prueba) y la Tabla 3
(validación cruzada k=5).
"""
import json
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

RUTA_CLEAN = sys.argv[1] if len(sys.argv) > 1 else "sniiv_2013_2025_clean.csv"
RUTA_NB2 = sys.argv[2] if len(sys.argv) > 2 else "2_train_model.ipynb"
RUTA_SALIDA_CSV = "SNIIV_2016_2025_AGRUPADO_CORREGIDO.csv"
RUTA_RESULTADOS = "resultados_pipeline_corregido.json"


def extraer_dict(nb_path, marcador):
    """Extrae el diccionario monto_limits de la celda que contiene el marcador."""
    nb = json.load(open(nb_path, encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c["source"])
        if marcador in src:
            m = re.search(r"monto_limits\s*=\s*\{(.*?)\}", src, re.S)
            ns = {}
            exec("monto_limits = {" + m.group(1) + "}", ns)
            return ns["monto_limits"]
    raise RuntimeError(f"No se encontró la celda con el marcador: {marcador}")


def mapear_limites(df, limits, default):
    llaves = list(zip(df["año"].astype(int), df["vivienda_valor"].astype(int)))
    return pd.Series(llaves, index=df.index).map(lambda k: limits.get(k, default))


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


res = {}

# ------------------------- 1. Datos y filtro 2016+ -------------------------
df = pd.read_csv(RUTA_CLEAN)
res["registros_clean"] = len(df)
df = df[df["año"] >= 2016].copy()
res["registros_2016"] = len(df)
print(f"Registros tras Isolation Forest : {res['registros_clean']:,}")
print(f"Registros 2016-2025             : {res['registros_2016']:,}")

# ------------------- 2. Límites de UMA desde el cuaderno 2 -----------------
low = extraer_dict(RUTA_NB2, "menor al límite")
up = extraer_dict(RUTA_NB2, "mayor al límite")
print(f"Límites inferiores: {len(low)} entradas; superiores: {len(up)} entradas")

# --- 2a. Reproducción del filtro CON el error (verificación del diagnóstico)
inf_bug = pd.Series(
    list(zip(df["año"].astype(int), df["cve_ent"].astype(int))), index=df.index
).map(lambda k: low.get(k, float("-inf")))
df_bug = df[df["monto"] >= inf_bug]
sup_bug = mapear_limites(df_bug, up, float("inf"))
df_bug = df_bug[df_bug["monto"] <= sup_bug]
res["registros_uma_con_bug"] = len(df_bug)
print(f"Filtro UMA CON el error         : {res['registros_uma_con_bug']:,} "
      f"(artículo reporta 1 425 985)")

# --- 2b. Filtro CORREGIDO: ambos límites por (año, vivienda_valor)
inf_ok = mapear_limites(df, low, float("-inf"))
sup_ok = mapear_limites(df, up, float("inf"))
df_ok = df[(df["monto"] >= inf_ok) & (df["monto"] <= sup_ok)].copy()
res["registros_uma_corregido"] = len(df_ok)
print(f"Filtro UMA CORREGIDO            : {res['registros_uma_corregido']:,}")

# ------------------------- 3. Agregación ----------------------------------
grouped = (
    df_ok.groupby(["año", "cve_ent", "cve_mun", "modalidad",
                   "ingresos_rango", "vivienda_valor"])["monto"]
    .mean().reset_index().rename(columns={"monto": "monto_promedio"})
)
res["observaciones_agrupadas"] = len(grouped)
grouped.to_csv(RUTA_SALIDA_CSV, index=False)
print(f"Observaciones agrupadas         : {res['observaciones_agrupadas']:,}")

# ------------------- 4. Modelos (pipeline del cuaderno 4) ------------------
X = grouped.drop("monto_promedio", axis=1)
y = grouped["monto_promedio"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
res["n_entrenamiento"] = len(X_train)
res["n_prueba"] = len(X_test)

modelos = {
    "RF": RandomForestRegressor(n_estimators=200, max_depth=15,
                                min_samples_split=5, min_samples_leaf=2,
                                max_features="sqrt", random_state=42, n_jobs=-1),
    "DT": DecisionTreeRegressor(random_state=42),
    "LR": LinearRegression(),
}

res["metricas"] = {}
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    pred_tr = modelo.predict(X_train)
    pred_te = modelo.predict(X_test)
    res["metricas"][nombre] = {
        "r2_entrenamiento": round(r2_score(y_train, pred_tr), 4),
        "r2_prueba": round(r2_score(y_test, pred_te), 4),
        "rmse_prueba": round(float(np.sqrt(mean_squared_error(y_test, pred_te)))),
        "mape_prueba": round(float(mape(y_test, pred_te)), 2),
    }
    print(nombre, res["metricas"][nombre])

# ------------------- 5. Validación cruzada k=5 (cuaderno 4) ----------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
res["cv"] = {}
for nombre, modelo in modelos.items():
    scores = cross_val_score(modelo, X, y, cv=kf, scoring="r2", n_jobs=-1)
    res["cv"][nombre] = {
        "r2_medio": round(scores.mean(), 4),
        "sigma": round(scores.std(), 4),
        "r2_min": round(scores.min(), 4),
        "r2_max": round(scores.max(), 4),
        "pliegues": [round(s, 4) for s in scores],
    }
    print(nombre, "CV:", res["cv"][nombre])

json.dump(res, open(RUTA_RESULTADOS, "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\nResultados guardados en", RUTA_RESULTADOS)
