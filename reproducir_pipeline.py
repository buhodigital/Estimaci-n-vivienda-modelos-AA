# -*- coding: utf-8 -*-
"""
Reproducción íntegra del pipeline del artículo 2058 (notebook 1 + script 5)
para responder los comentarios del revisor:
 - C353: cifras exactas de la cadena de depuración (dropna, modalidad,
   percentiles, Isolation Forest)
 - C358: desglose del doble filtro UMA (límite inferior vs superior)
 - C359: distribución de tamaños de grupo tras la agregación
 - C379: tabla de registros por entidad federativa
 - Verificación de Tablas 2 y 3 (métricas y validación cruzada)
 - C376: correlaciones moderadas (año-vivienda_valor, cve_ent-cve_mun)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
res = {}

# ---------------- 1. Consolidación (notebook 1) ----------------------------
archivos = [BASE / "db_sniiv" / f"{a}.csv" for a in range(2013, 2026)]
COLS = ["año", "mes", "cve_ent", "entidad", "cve_mun", "municipio", "organismo",
        "modalidad", "destino", "tipo", "sexo", "edad_rango", "ingresos_rango",
        "vivienda_valor", "acciones", "monto"]
frames = []
for a in archivos:
    d = pd.read_csv(a, encoding="ISO-8859-1")
    d.columns = [c.strip().lstrip("﻿") for c in d.columns]
    d = d.rename(columns={"minicipio": "municipio", "anio": "año", "ano": "año"})
    faltan = [c for c in COLS if c not in d.columns]
    if faltan:
        print(f"ATENCION {a.name}: faltan columnas {faltan}; presentes={list(d.columns)}", flush=True)
    d = d[[c for c in COLS if c in d.columns]]
    print(f"{a.name}: {len(d):,} registros", flush=True)
    frames.append(d)
datos = pd.concat(frames, ignore_index=True)
res["registros_iniciales"] = len(datos)
print(f"TOTAL inicial: {len(datos):,} (notebook: 4 440 644)", flush=True)
res["registros_por_anio_iniciales"] = datos["año"].value_counts().sort_index().to_dict()

# ---------------- 2. dropna -------------------------------------------------
datos = datos.dropna()
res["tras_dropna"] = len(datos)
print(f"tras dropna: {len(datos):,} (notebook: 3 175 866)", flush=True)

datos["cve_ent"] = datos["cve_ent"].astype("int64")
datos["cve_mun"] = datos["cve_mun"].astype("int64")

# ---------------- 3. filtro de modalidad (1=nueva, 3=usada) ----------------
df = datos[datos["modalidad"].isin([1, 3])].copy()
res["tras_modalidad"] = len(df)
res["eliminados_modalidad"] = res["tras_dropna"] - res["tras_modalidad"]
print(f"tras modalidad in (1,3): {len(df):,}  (eliminados: {res['eliminados_modalidad']:,})", flush=True)

df = df.drop(columns=["mes", "destino", "edad_rango", "sexo", "organismo",
                      "tipo", "acciones", "entidad", "municipio"])

# ---------------- 4. truncamiento por percentiles ---------------------------
q_lo = df["monto"].quantile(0.0001)
q_hi = df["monto"].quantile(0.9999)
df = df[(df["monto"] > q_lo) & (df["monto"] < q_hi)]
res["tras_percentiles"] = len(df)
res["eliminados_percentiles"] = res["tras_modalidad"] - res["tras_percentiles"]
print(f"tras percentiles: {len(df):,} (notebook: 2 620 731; eliminados: {res['eliminados_percentiles']:,})", flush=True)

# ---------------- 5. Isolation Forest ---------------------------------------
from sklearn.ensemble import IsolationForest
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
iso = IsolationForest(contamination=0.00001, random_state=42, n_estimators=100)
mask = iso.fit_predict(df[num_cols]) == 1
df = df[mask].copy()
res["tras_isolation"] = len(df)
res["eliminados_isolation"] = res["tras_percentiles"] - res["tras_isolation"]
print(f"tras Isolation Forest: {len(df):,} (notebook: 2 620 707; eliminados: {res['eliminados_isolation']})", flush=True)

# ---------------- 6. filtro 2016+ -------------------------------------------
df = df[df["año"] >= 2016].copy()
res["tras_2016"] = len(df)
print(f"tras año>=2016: {len(df):,} (notebook: 2 125 376)", flush=True)

# ---------------- 7. doble filtro UMA (corregido) con desglose --------------
def extraer_dict(nb_path, marcador):
    nb = json.load(open(nb_path, encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c["source"])
        if marcador in src:
            m = re.search(r"monto_limits\s*=\s*\{(.*?)\}", src, re.S)
            ns = {}
            exec("monto_limits = {" + m.group(1) + "}", ns)
            return ns["monto_limits"]
    raise RuntimeError(marcador)

df[["monto"]].to_csv(BASE / "sniiv_2016_2025_prefiltro_repro.csv", index=False)

low = extraer_dict(BASE / "2_train_model.ipynb", "menor al límite")
up = extraer_dict(BASE / "2_train_model.ipynb", "mayor al límite")

llaves = list(zip(df["año"].astype(int), df["vivienda_valor"].astype(int)))
inf = pd.Series(llaves, index=df.index).map(lambda k: low.get(k, float("-inf")))
sup = pd.Series(llaves, index=df.index).map(lambda k: up.get(k, float("inf")))

bajo = df["monto"] < inf
alto = df["monto"] > sup
res["uma_excluidos_inferior"] = int(bajo.sum())
res["uma_excluidos_superior"] = int(alto.sum())
res["uma_excluidos_total"] = int((bajo | alto).sum())
df_ok = df[~(bajo | alto)].copy()
res["tras_uma"] = len(df_ok)
pct = res["uma_excluidos_total"] / res["tras_2016"] * 100
print(f"filtro UMA: excluidos por limite inferior={bajo.sum():,} "
      f"({bajo.sum()/res['tras_2016']*100:.2f}%), superior={alto.sum():,} "
      f"({alto.sum()/res['tras_2016']*100:.2f}%), total={res['uma_excluidos_total']:,} ({pct:.2f}%)", flush=True)
print(f"tras UMA corregido: {len(df_ok):,} (articulo: 839 542)", flush=True)

# desglose por año (informativo)
res["uma_desglose_por_anio"] = {
    int(a): {"inferior": int(bajo[df["año"] == a].sum()),
             "superior": int(alto[df["año"] == a].sum())}
    for a in sorted(df["año"].unique())
}

# ---------------- 8. correlación de Spearman (C376) -------------------------
CORR_VARS = ["año", "cve_ent", "cve_mun", "ingresos_rango", "vivienda_valor", "monto"]
corr = df_ok[CORR_VARS].corr(method="spearman")
res["spearman"] = {f"{a}|{b}": round(float(corr.loc[a, b]), 4)
                   for i, a in enumerate(CORR_VARS) for b in CORR_VARS[i+1:]}
print("Spearman:", {k: v for k, v in res["spearman"].items()}, flush=True)

# ---------------- 9. distribución por entidad (C379) ------------------------
ENT = {1:"Aguascalientes",2:"Baja California",3:"Baja California Sur",4:"Campeche",
5:"Coahuila",6:"Colima",7:"Chiapas",8:"Chihuahua",9:"Ciudad de México",10:"Durango",
11:"Guanajuato",12:"Guerrero",13:"Hidalgo",14:"Jalisco",15:"México",16:"Michoacán",
17:"Morelos",18:"Nayarit",19:"Nuevo León",20:"Oaxaca",21:"Puebla",22:"Querétaro",
23:"Quintana Roo",24:"San Luis Potosí",25:"Sinaloa",26:"Sonora",27:"Tabasco",
28:"Tamaulipas",29:"Tlaxcala",30:"Veracruz",31:"Yucatán",32:"Zacatecas"}
ent_counts = df_ok["cve_ent"].value_counts().sort_values(ascending=False)
res["registros_por_entidad"] = [
    {"cve_ent": int(k), "entidad": ENT[int(k)], "n": int(v),
     "pct": round(v / len(df_ok) * 100, 2)}
    for k, v in ent_counts.items()
]
print("Top 10 entidades:", res["registros_por_entidad"][:10], flush=True)

# ---------------- 10. agregación y tamaños de grupo (C359) -------------------
VARS = ["año", "cve_ent", "cve_mun", "modalidad", "ingresos_rango", "vivienda_valor"]
g = df_ok.groupby(VARS)["monto"].agg(["mean", "count"]).reset_index()
g = g.rename(columns={"mean": "monto_promedio", "count": "n_creditos"})
res["observaciones_agrupadas"] = len(g)
print(f"observaciones agrupadas: {len(g):,} (articulo: 140 870)", flush=True)

tam = g["n_creditos"]
res["tam_grupo"] = {
    "min": int(tam.min()), "p25": float(tam.quantile(0.25)),
    "mediana": float(tam.median()), "media": round(float(tam.mean()), 2),
    "p75": float(tam.quantile(0.75)), "p90": float(tam.quantile(0.90)),
    "max": int(tam.max()),
}
bins = {"1": int((tam == 1).sum()), "2-5": int(((tam >= 2) & (tam <= 5)).sum()),
        "6-20": int(((tam >= 6) & (tam <= 20)).sum()),
        "21-100": int(((tam >= 21) & (tam <= 100)).sum()),
        ">100": int((tam > 100).sum())}
res["tam_grupo_bins"] = bins
res["tam_grupo_bins_pct"] = {k: round(v / len(g) * 100, 2) for k, v in bins.items()}
print("tam grupo:", res["tam_grupo"], flush=True)
print("bins:", res["tam_grupo_bins"], res["tam_grupo_bins_pct"], flush=True)

g.to_csv(BASE / "SNIIV_2016_2025_AGRUPADO_REPRO.csv", index=False)
df_ok.to_csv(BASE / "sniiv_2016_2025_filtrado_repro.csv", index=False)

# ---------------- 11. modelos (Tabla 2) y CV (Tabla 3) -----------------------
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

X = g[VARS]
y = g["monto_promedio"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
res["n_entrenamiento"] = len(X_tr)
res["n_prueba"] = len(X_te)

modelos = {
    "RF": RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5,
                                min_samples_leaf=2, max_features="sqrt",
                                random_state=42, n_jobs=-1),
    "DT": DecisionTreeRegressor(random_state=42),
    "LR": LinearRegression(),
}
res["metricas"] = {}
for nom, m in modelos.items():
    m.fit(X_tr, y_tr)
    p_tr, p_te = m.predict(X_tr), m.predict(X_te)
    res["metricas"][nom] = {
        "r2_entrenamiento": round(float(r2_score(y_tr, p_tr)), 4),
        "r2_prueba": round(float(r2_score(y_te, p_te)), 4),
        "rmse_prueba": round(float(np.sqrt(mean_squared_error(y_te, p_te)))),
        "mape_prueba": round(float(mape(y_te, p_te)), 2),
    }
    print(nom, res["metricas"][nom], flush=True)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
res["cv"] = {}
for nom, m in modelos.items():
    s = cross_val_score(m, X, y, cv=kf, scoring="r2", n_jobs=-1)
    res["cv"][nom] = {"r2_medio": round(float(s.mean()), 4),
                      "sigma": round(float(s.std()), 4),
                      "r2_min": round(float(s.min()), 4),
                      "r2_max": round(float(s.max()), 4)}
    print(nom, "CV:", res["cv"][nom], flush=True)

# importancia de variables RF
rf = modelos["RF"]
res["importancia_rf"] = {v: round(float(i), 4)
                         for v, i in zip(VARS, rf.feature_importances_)}
print("importancias:", res["importancia_rf"], flush=True)

json.dump(res, open(BASE / "resultados_reproduccion.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=str)
print("\nLISTO -> resultados_reproduccion.json", flush=True)
