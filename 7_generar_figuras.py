# -*- coding: utf-8 -*-
"""
Genera las figuras del artículo con la base corregida (pipeline del script 5).

Salidas (300 dpi, en la carpeta figuras_corregidas/):
  - figura2_heatmap_spearman.png (Figura 2 del artículo) : matriz de correlación de Spearman,
    6 variables finales + monto, sobre la base filtrada corregida (839 542).
  - figura3_dispersion_geografica.png (Figura 3 del artículo) : dispersión
    geográfica por municipio,
    coloreada por segmento de valor de vivienda.
  - figura4_distribuciones_uma.png (Figura 4 del artículo) : (a) montos antes del
    filtro UMA y (b) después (figura conjunta pedida por el revisor).
  - figura5_dispersion_rf.png (Figura 5 del artículo) : (a) real vs predicho RF en entrenamiento y
    (b) en prueba (figura conjunta pedida por el revisor).
  - figuras_resultados.json : matriz de Spearman y métricas del RF, para
    actualizar el texto del artículo.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

BASE_DIR = Path(__file__).parent
RUTA_CLEAN = Path(r"D:\DSC\Artículo Tamaulipas\Artículo de tamaulipas\Rev. 22022026\sniiv_2013_2025_clean.csv")
RUTA_COORD = Path(r"D:\DSC\Artículo Tamaulipas\Artículo de tamaulipas\Rev. 22022026\sniiv_2013_2025_coord.csv")
RUTA_NB2 = BASE_DIR / "2_train_model.ipynb"
SALIDA = BASE_DIR / "figuras_corregidas"
SALIDA.mkdir(exist_ok=True)

VARS = ["año", "cve_ent", "cve_mun", "modalidad", "ingresos_rango", "vivienda_valor"]
plt.rcParams.update({"font.size": 9, "figure.dpi": 100})
res = {}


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


# ---------------------- pipeline corregido (script 5) ----------------------
print("Cargando base limpia...", flush=True)
df = pd.read_csv(RUTA_CLEAN)
df2016 = df[df["año"] >= 2016].copy()
print(f"clean={len(df):,}  2016+={len(df2016):,}", flush=True)

low = extraer_dict(RUTA_NB2, "menor al límite")
up = extraer_dict(RUTA_NB2, "mayor al límite")
llaves = list(zip(df2016["año"].astype(int), df2016["vivienda_valor"].astype(int)))
inf = pd.Series(llaves, index=df2016.index).map(lambda k: low.get(k, float("-inf")))
sup = pd.Series(llaves, index=df2016.index).map(lambda k: up.get(k, float("inf")))
df_ok = df2016[(df2016["monto"] >= inf) & (df2016["monto"] <= sup)].copy()
print(f"filtro UMA corregido={len(df_ok):,}", flush=True)
res["registros_2016"] = len(df2016)
res["registros_uma_corregido"] = len(df_ok)

grouped = (df_ok.groupby(VARS)["monto"].mean().reset_index()
           .rename(columns={"monto": "monto_promedio"}))
print(f"agrupadas={len(grouped):,}", flush=True)
res["observaciones_agrupadas"] = len(grouped)

# ---------------- Figura 2: heatmap de Spearman ----------------------------
# 'modalidad' se excluye de la matriz de correlación por ser una variable
# categórica NOMINAL (no ordinal): tras el filtro solo quedan 2 categorías
# (1 = nueva, 3 = usada), por lo que un coeficiente de rangos carece de
# significado. Se mantiene como predictor en el modelo, pero no en esta figura.
print("Figura 2 (articulo): Spearman...", flush=True)
CORR_VARS = [v for v in VARS if v != "modalidad"]
cols = CORR_VARS + ["monto"]
corr = df_ok[cols].corr(method="spearman")
res["spearman"] = {f"{a}|{b}": round(corr.loc[a, b], 4)
                   for i, a in enumerate(cols) for b in cols[i + 1:]}

# etiquetas breves en los ejes (los identificadores se reservan para la Tabla 1)
ETIQ = {"año": "año", "cve_ent": "entidad", "cve_mun": "municipio",
        "ingresos_rango": "rango de ingresos",
        "vivienda_valor": "valor de la vivienda", "monto": "monto"}
labels = [ETIQ[c] for c in cols]
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(cols)), labels)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.55 else "black", fontsize=9)
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("Coeficiente de correlación de Spearman (ρ)")
ax.set_title("Matriz de correlación de Spearman entre las cinco variables\n"
             "predictoras ordinales y el monto de financiamiento aprobado (n = "
             f"{len(df_ok):,} registros)".replace(",", " "))
fig.tight_layout()
fig.savefig(SALIDA / "figura2_heatmap_spearman.png", dpi=300)
plt.close(fig)

# ---------------- Figura 2: dispersión geográfica ---------------------------
print("Figura 3 (articulo): dispersión geográfica...", flush=True)
coords = (pd.read_csv(RUTA_COORD, usecols=["cve_ent", "cve_mun", "LAT_DEC", "LON_DEC"])
          .groupby(["cve_ent", "cve_mun"], as_index=False).first())
geo = df_ok.merge(coords, on=["cve_ent", "cve_mun"], how="inner")
print(f"con coordenadas={len(geo):,}", flush=True)

fig, ax = plt.subplots(figsize=(7.8, 6.0))
cmap = plt.get_cmap("viridis", 6)
etiquetas = {1: "1: Económica", 2: "2: Popular", 3: "3: Tradicional",
             4: "4: Media", 5: "5: Residencial", 6: "6: Residencial plus"}
for seg in sorted(geo["vivienda_valor"].astype(int).unique()):
    sub = geo[geo["vivienda_valor"].astype(int) == seg]
    ax.scatter(sub["LON_DEC"], sub["LAT_DEC"], s=0.6, alpha=0.35,
               color=cmap(seg - 1), label=etiquetas.get(seg, str(seg)),
               rasterized=True)
leg = ax.legend(title="Segmento de valor de la vivienda", markerscale=14,
                loc="lower left", fontsize=8)
ax.set_xlabel("Longitud (grados)")
ax.set_ylabel("Latitud (grados)")
ax.set_title("Distribución geográfica de los créditos hipotecarios por municipio,\n"
             "coloreados por segmento de valor de la vivienda "
             f"(n = {len(geo):,} registros)".replace(",", " "))
fig.tight_layout()
fig.savefig(SALIDA / "figura3_dispersion_geografica.png", dpi=300)
plt.close(fig)

# -------- Figura 3 (conjunta a/b): distribuciones antes/después UMA ---------
print("Figura 4 (articulo): distribuciones antes/después...", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
bins = np.linspace(0, 3_000_000, 90)
LIM = 3_000_000
for ax, serie, color, sub, n_total in [
        (axes[0], df2016["monto"], "#7f7f7f",
         "(a) Antes del filtro por rangos de UMA", len(df2016)),
        (axes[1], df_ok["monto"], "#2166ac",
         "(b) Después del filtro por rangos de UMA", len(df_ok))]:
    ax.hist(serie, bins=bins, range=(0, LIM), color=color, edgecolor="none")
    pct = (serie <= LIM).mean() * 100
    ax.set_title(f"{sub}\n(n = {n_total:,} registros)".replace(",", " "))
    ax.annotate(f"Se muestran montos ≤ 3 M MXN\n({pct:.1f}% de los registros)",
                xy=(0.97, 0.85), xycoords="axes fraction", ha="right",
                fontsize=8, color="#444444")
    ax.set_xlabel("Monto de financiamiento aprobado (MXN)")
    ax.set_ylabel("Número de créditos")
    ax.ticklabel_format(style="plain", axis="y")
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} M"))
fig.suptitle("Distribución del monto de financiamiento antes (a) y después (b) "
             "del filtro por rangos normativos de UMA", y=1.02)
fig.tight_layout()
fig.savefig(SALIDA / "figura4_distribuciones_uma.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

# ---------- Figura 4 (conjunta a/b): RF real vs predicho --------------------
print("Figura 5 (articulo): entrenando RF...", flush=True)
X = grouped[VARS]
y = grouped["monto_promedio"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5,
                           min_samples_leaf=2, max_features="sqrt",
                           random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
pred_tr, pred_te = rf.predict(X_tr), rf.predict(X_te)
r2_tr, r2_te = r2_score(y_tr, pred_tr), r2_score(y_te, pred_te)
res["rf"] = {"r2_entrenamiento": round(r2_tr, 4), "r2_prueba": round(r2_te, 4),
             "n_entrenamiento": len(X_tr), "n_prueba": len(X_te)}
print(f"RF R2 train={r2_tr:.4f} test={r2_te:.4f}", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
lim = (0, max(y.max(), pred_tr.max(), pred_te.max()) * 1.02)
for ax, yy, pp, r2, sub, n in [
        (axes[0], y_tr, pred_tr, r2_tr, "(a) Conjunto de entrenamiento", len(y_tr)),
        (axes[1], y_te, pred_te, r2_te, "(b) Conjunto de prueba", len(y_te))]:
    ax.scatter(yy, pp, s=1.5, alpha=0.25, color="#2166ac", rasterized=True)
    ax.plot(lim, lim, color="#b2182b", lw=1.2, label="Predicción perfecta (y = x)")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Monto promedio real (MXN)")
    ax.set_ylabel("Monto promedio predicho (MXN)")
    ax.set_title(f"{sub}\nR² = {r2:.3f} (n = {n:,})".replace(",", " "))
    ax.legend(loc="upper left", fontsize=8)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} M"))
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} M"))
fig.suptitle("Valores reales frente a predichos del modelo Bosques Aleatorios (RF) "
             "en entrenamiento (a) y prueba (b)", y=1.02)
fig.tight_layout()
fig.savefig(SALIDA / "figura5_dispersion_rf.png", dpi=300, bbox_inches="tight")
plt.close(fig)

json.dump(res, open(SALIDA / "figuras_resultados.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("LISTO. Figuras en", SALIDA, flush=True)
