# -*- coding: utf-8 -*-
"""
PRUEBA: copia de 5_pipeline_corregido_UMA.py OMITIENDO el paso de agregación.

Idéntico al pipeline corregido (filtro de UMA por año y vivienda_valor),
pero los modelos se entrenan directamente sobre los registros individuales
(variable objetivo: monto), en lugar de sobre el promedio por combinación
única de predictores (monto_promedio). Permite comparar cuánto del
desempeño reportado depende de la agregación.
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
RUTA_RESULTADOS = "resultados_prueba_sin_agregacion.json"


def extraer_dict(nb_path, marcador):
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
print(f"Registros 2016-2025             : {res['registros_2016']:,}")

# ------------------- 2. Filtro de UMA corregido ----------------------------
low = extraer_dict(RUTA_NB2, "menor al límite")
up = extraer_dict(RUTA_NB2, "mayor al límite")
inf_ok = mapear_limites(df, low, float("-inf"))
sup_ok = mapear_limites(df, up, float("inf"))
df_ok = df[(df["monto"] >= inf_ok) & (df["monto"] <= sup_ok)].copy()
res["registros_uma_corregido"] = len(df_ok)
print(f"Filtro UMA CORREGIDO            : {res['registros_uma_corregido']:,}")

# ------------------- 3. SIN agregación: registros individuales -------------
print("SIN agregación: se modela el monto individual de cada crédito")
X = df_ok[["año", "cve_ent", "cve_mun", "modalidad",
           "ingresos_rango", "vivienda_valor"]]
y = df_ok["monto"]

# ------------------- 4. Modelos (pipeline del cuaderno 4) ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
res["n_entrenamiento"] = len(X_train)
res["n_prueba"] = len(X_test)
print(f"Entrenamiento: {len(X_train):,} | Prueba: {len(X_test):,}")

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
    print(nombre, res["metricas"][nombre], flush=True)

# ------------------- 5. Validación cruzada k=5 -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
res["cv"] = {}
for nombre, modelo in modelos.items():
    scores = cross_val_score(modelo, X, y, cv=kf, scoring="r2", n_jobs=-1)
    res["cv"][nombre] = {
        "r2_medio": round(float(scores.mean()), 4),
        "sigma": round(float(scores.std()), 4),
        "r2_min": round(float(scores.min()), 4),
        "r2_max": round(float(scores.max()), 4),
    }
    print(nombre, "CV:", res["cv"][nombre], flush=True)

json.dump(res, open(RUTA_RESULTADOS, "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\nResultados guardados en", RUTA_RESULTADOS)
