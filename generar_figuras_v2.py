# -*- coding: utf-8 -*-
"""
Regenera las 5 figuras del artículo atendiendo los comentarios del revisor:
 - Figura 1 (cascada): cifras exactas de la depuración (C353) y rótulos con
   mayúscula inicial (C464).
 - Figura 2 (heatmap): etiquetas con mayúscula inicial (C464).
 - Figura 3 (mapa): contornos del territorio nacional y de las entidades
   federativas (C379).
 - Figura 4 (histogramas): misma escala en el eje Y en ambos paneles (C473).
 - Figura 5 (dispersión RF): regenerada por consistencia.
Requiere: resultados_reproduccion.json, sniiv_2016_2025_filtrado_repro.csv,
SNIIV_2016_2025_AGRUPADO_REPRO.csv, mexico_states.json,
archivo_municipio_filtrado.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BASE = Path(__file__).parent
SAL = BASE / "figuras_v2"
SAL.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 100})

res = json.load(open(BASE / "resultados_reproduccion.json", encoding="utf-8"))
fmt = lambda n: f"{n:,}".replace(",", " ")

# ------------------------------- Figura 1 -----------------------------------
etapas = [
    ("Registros SNIIV 2013-2025\n(base de datos original, 16 variables)",
     res["registros_iniciales"], "#f0f0f0"),
    ("Supresión de registros con\nvalores faltantes",
     res["tras_dropna"], "#f0f0f0"),
    ("Filtro de modalidad: solo vivienda nueva\n"
     f"o usada ({fmt(res['eliminados_modalidad'])} registros); truncamiento\n"
     f"por percentiles de monto, 0.01 % por cola\n"
     f"({fmt(res['eliminados_percentiles'])} registros) e Isolation Forest\n"
     f"({res['eliminados_isolation']} atípicos)",
     res["tras_isolation"], "#f0f0f0"),
    ("Exclusión de años 2013-2015\n(previos a la vigencia de la UMA)",
     res["tras_2016"], "#f0f0f0"),
    ("Doble filtro por rangos normativos de UMA\n"
     f"({fmt(res['uma_excluidos_inferior'])} bajo el límite inferior y\n"
     f"{fmt(res['uma_excluidos_superior'])} sobre el límite superior,\n"
     "por año y clasificación de la vivienda)",
     res["tras_uma"], "#f0f0f0"),
    ("Agregación por combinaciones únicas de los\n"
     "6 predictores (promedio de monto por grupo)",
     res["observaciones_agrupadas"], "#e2efda"),
]
ALTO = 0.75          # media altura de cada caja
PASO = 2             # separacion vertical entre centros de caja
fig, ax = plt.subplots(figsize=(4.9, 7.3))
ax.set_xlim(0, 10); ax.set_ylim(0, len(etapas) * PASO); ax.axis("off")
for i, (txt, n, color) in enumerate(etapas):
    y = len(etapas) * PASO - PASO * i - 1
    ax.add_patch(plt.Rectangle((0.2, y - ALTO), 6.4, 2 * ALTO, facecolor=color,
                               edgecolor="black", lw=0.8, joinstyle="round"))
    ax.text(3.4, y, txt, ha="center", va="center", fontsize=7.6)
    ax.add_patch(plt.Rectangle((7.0, y - 0.55), 2.8, 1.1, facecolor="white",
                               edgecolor="black", lw=0.8))
    extra = "\nobservaciones" if i == len(etapas) - 1 else ""
    ax.text(8.4, y, fmt(n) + extra, ha="center", va="center",
            fontsize=8.6, fontweight="bold")
    if i < len(etapas) - 1:
        # la flecha ocupa solo el hueco entre el borde inferior de esta caja
        # y el borde superior de la siguiente, sin invadir el texto
        ax.annotate("", xy=(3.4, y - PASO + ALTO), xytext=(3.4, y - ALTO),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0))
fig.tight_layout(pad=0.3)
fig.savefig(SAL / "figura1_cascada.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("figura 1 lista", flush=True)

if "--solo-fig1" in sys.argv:
    raise SystemExit(0)

# ------------------------------- datos --------------------------------------
df_ok = pd.read_csv(BASE / "sniiv_2016_2025_filtrado_repro.csv")
g = pd.read_csv(BASE / "SNIIV_2016_2025_AGRUPADO_REPRO.csv")

# ------------------------------- Figura 2 -----------------------------------
CORR_VARS = ["año", "cve_ent", "cve_mun", "ingresos_rango", "vivienda_valor", "monto"]
ETIQ = {"año": "Año", "cve_ent": "Entidad", "cve_mun": "Municipio",
        "ingresos_rango": "Rango de ingresos",
        "vivienda_valor": "Valor de la vivienda", "monto": "Monto"}
corr = df_ok[CORR_VARS].corr(method="spearman")
labels = [ETIQ[c] for c in CORR_VARS]
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.55 else "black", fontsize=9)
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("Coeficiente de correlación de Spearman (ρ)")
ax.set_title("Matriz de correlación de Spearman entre las cinco variables\n"
             "predictoras ordinales y el monto de financiamiento aprobado\n"
             f"(n = {fmt(len(df_ok))} registros)")
fig.tight_layout()
fig.savefig(SAL / "figura2_heatmap.png", dpi=300)
plt.close(fig)
print("figura 2 lista", flush=True)

# ------------------------------- Figura 3 -----------------------------------
coords = (pd.read_csv(BASE / "archivo_municipio_filtrado.csv", encoding="utf-8-sig")
          [["CVE_ENT", "CVE_MUN", "LAT_DEC", "LON_DEC"]]
          .groupby(["CVE_ENT", "CVE_MUN"], as_index=False).first()
          .rename(columns={"CVE_ENT": "cve_ent", "CVE_MUN": "cve_mun"}))
geo = df_ok.merge(coords, on=["cve_ent", "cve_mun"], how="inner")
print(f"registros con coordenadas: {len(geo):,}", flush=True)

gj = json.load(open(BASE / "mexico_states.json", encoding="utf-8"))

fig, ax = plt.subplots(figsize=(7.8, 6.0))
for feat in gj["features"]:
    geom = feat["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        for ring in poly:
            xs, ys = zip(*ring)
            ax.plot(xs, ys, color="#888888", lw=0.4, zorder=1)
cmap = plt.get_cmap("viridis", 6)
etiquetas = {1: "1: Económica", 2: "2: Popular", 3: "3: Tradicional",
             4: "4: Media", 5: "5: Residencial", 6: "6: Residencial plus"}
for seg in sorted(geo["vivienda_valor"].astype(int).unique()):
    sub = geo[geo["vivienda_valor"].astype(int) == seg]
    ax.scatter(sub["LON_DEC"], sub["LAT_DEC"], s=0.6, alpha=0.35,
               color=cmap(seg - 1), label=etiquetas.get(seg, str(seg)),
               rasterized=True, zorder=2)
ax.legend(title="Segmento de valor de la vivienda", markerscale=14,
          loc="lower left", fontsize=8)
ax.set_xlabel("Longitud (grados)")
ax.set_ylabel("Latitud (grados)")
ax.set_title("Distribución geográfica de los créditos hipotecarios por municipio,\n"
             "coloreados por segmento de valor de la vivienda "
             f"(n = {fmt(len(geo))} registros)")
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(SAL / "figura3_mapa.png", dpi=300)
plt.close(fig)
print("figura 3 lista", flush=True)

# ------------------------------- Figura 4 -----------------------------------
df2016_monto = None
# El panel (a) requiere los montos previos al filtro UMA: se reconstruyen del
# conjunto 2016+ previo al filtro (guardado por reproducir_pipeline como col.)
pre = pd.read_csv(BASE / "sniiv_2016_2025_prefiltro_repro.csv", usecols=["monto"])
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
bins = np.linspace(0, 3_000_000, 90)
LIM = 3_000_000
for ax, serie, color, sub, n_total in [
        (axes[0], pre["monto"], "#7f7f7f",
         "(a) Antes del filtro por rangos de UMA", len(pre)),
        (axes[1], df_ok["monto"], "#2166ac",
         "(b) Después del filtro por rangos de UMA", len(df_ok))]:
    ax.hist(serie, bins=bins, range=(0, LIM), color=color, edgecolor="none")
    pct = (serie <= LIM).mean() * 100
    ax.set_title(f"{sub}\n(n = {fmt(n_total)} registros)")
    ax.annotate(f"Se muestran montos ≤ 3 M MXN\n({pct:.1f} % de los registros)",
                xy=(0.97, 0.85), xycoords="axes fraction", ha="right",
                fontsize=8, color="#444444")
    ax.set_xlabel("Monto de financiamiento aprobado (MXN)")
    ax.ticklabel_format(style="plain", axis="y")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} M"))
axes[0].set_ylabel("Número de créditos")
fig.suptitle("Distribución del monto de financiamiento antes (a) y después (b) "
             "del filtro por rangos normativos de UMA\n"
             "(ambos paneles comparten la misma escala en el eje Y)", y=1.06)
fig.tight_layout()
fig.savefig(SAL / "figura4_distribuciones.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("figura 4 lista", flush=True)

# ------------------------------- Figura 5 -----------------------------------
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

VARS = ["año", "cve_ent", "cve_mun", "modalidad", "ingresos_rango", "vivienda_valor"]
X = g[VARS]
y = g["monto_promedio"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5,
                           min_samples_leaf=2, max_features="sqrt",
                           random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
p_tr, p_te = rf.predict(X_tr), rf.predict(X_te)
r2_tr, r2_te = r2_score(y_tr, p_tr), r2_score(y_te, p_te)
print(f"RF r2 train={r2_tr:.4f} test={r2_te:.4f}", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
lim = (0, max(y.max(), p_tr.max(), p_te.max()) * 1.02)
for ax, yy, pp, r2, sub in [
        (axes[0], y_tr, p_tr, r2_tr, "(a) Conjunto de entrenamiento"),
        (axes[1], y_te, p_te, r2_te, "(b) Conjunto de prueba")]:
    ax.scatter(yy, pp, s=1.5, alpha=0.25, color="#2166ac", rasterized=True)
    ax.plot(lim, lim, color="#b2182b", lw=1.2, label="Predicción perfecta (y = x)")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Monto promedio real (MXN)")
    ax.set_ylabel("Monto promedio predicho (MXN)")
    ax.set_title(f"{sub}\nR² = {r2:.3f} (n = {fmt(len(yy))})")
    ax.legend(loc="upper left", fontsize=8)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} M"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} M"))
fig.suptitle("Valores reales frente a predichos del modelo Bosques Aleatorios (RF) "
             "en entrenamiento (a) y prueba (b)", y=1.02)
fig.tight_layout()
fig.savefig(SAL / "figura5_dispersion.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("LISTO figuras en", SAL, flush=True)
