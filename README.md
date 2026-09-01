# Estimación-vivienda-modelos-AA
Estimación del monto de financiamiento para vivienda en México mediante modelos de Aprendizaje Automático: un análisis basado en datos del SNIIV
La estimación del monto del financiamiento hipotecario es un elemento fundamental en la valuación de propiedades. Para calcular el valor medio de los créditos hipotecarios en México, este estudio empleó modelos de aprendizaje automático (AA): Bosques Aleatorios (RF, por sus siglas en inglés: Random Forest), Árboles de Decisión (DT, por sus siglas en inglés: Decision Tree) y Regresión Lineal (LR, por sus siglas en inglés: Linear Regression), a partir de datos administrativos del Sistema Nacional de Información e Indicadores de Vivienda (SNIIV), correspondientes al periodo 2016-2025, que incluye un total de 4 440 644 registros financieros. Después de un proceso de depuración que comprendió el filtrado por rangos de UMA, la supresión de valores faltantes y la identificación de anomalías multivariadas a través del método Isolation Forest, se logró un conjunto compuesto por 164 778 observaciones representativas, las cuales fueron organizadas en combinaciones únicas de predictores. Para comprobar la estabilidad de los modelos, se utilizó una validación cruzada de cinco pliegues; además, su desempeño fue evaluado con las métricas RMSE, MAPE y R² en un conjunto de prueba. El modelo RF mostró el rendimiento más alto en general, llegando a un R² de 0.821, un RMSE de 333 171 y un MAPE de 31.78%, con una variabilidad mínima entre los pliegues (σ = 0.003). Se deduce que el AA, en especial el algoritmo RF, es un instrumento con capacidad para complementar los métodos tradicionales de valuación, si bien su uso completo exige incluir variables físicas adicionales del inmueble y también incorporarse al marco regulatorio actual.

###############################
BD: https://sniiv.sedatu.gob.mx/Reporte/Datos_abiertos
###############################

---

## Reproducción con el corte de datos del 31 de agosto de 2026

La SEDATU republica periódicamente los archivos de datos abiertos del SNIIV. Al
reproducir el flujo completo en esa fecha, el total inicial resultó de
**4 515 891 registros** en lugar de los 4 440 644 usados en la
primera versión del análisis, por lo que todas las cifras se recalcularon. Las
conclusiones no cambian: RF sigue siendo el modelo de mejor desempeño.

### Cadena de depuración (cifras exactas)

| Etapa | Registros |
|---|---|
| Registros iniciales 2013–2025 | 4 515 891 |
| Tras supresión de valores faltantes | 3 237 394 |
| Filtro de modalidad (−622 748) | 2 614 646 |
| Truncamiento por percentiles (−11 180) | 2 603 466 |
| Isolation Forest (−27) | 2 603 439 |
| Exclusión de 2013–2015 | 2 108 109 |
| Doble filtro por rangos de UMA (−1 278 567) | 829 542 |
| Agregación por combinaciones únicas | 139 069 |

La suma de etapas es exacta: 622 748 + 11 180 + 27 = 633 955.

El truncamiento por percentiles elimina más del 0.02 % nominal porque el
percentil inferior del monto es exactamente 0.00 pesos: la desigualdad estricta
descarta además los 10 906 registros con monto nulo y 12 con monto negativo.

El doble filtro por rangos normativos de UMA excluye
696 270 registros por debajo del límite inferior
(33.03 %) y
582 297 por encima del superior
(27.62 %).

### Agregación

Cada combinación única de los 6 predictores agrupa en promedio 5.96
créditos (mediana 3; rango 1–81).

### Métricas sobre el conjunto de prueba (20 %)

| Modelo | R² entrenamiento | R² prueba | RMSE (MXN) | MAPE |
|---|---|---|---|---|
| RF | 0.982 | 0.970 | 187 250 | 11.48 % |
| DT | 1.000 | 0.941 | 262 104 | 14.15 % |
| LR | 0.703 | 0.704 | 587 520 | 74.95 % |

### Validación cruzada (k = 5)

| Modelo | R² promedio | σ | Rango por pliegue |
|---|---|---|---|
| RF | 0.970 | 0.0003 | 0.970 – 0.971 |
| DT | 0.943 | 0.0014 | 0.941 – 0.945 |
| LR | 0.703 | 0.0011 | 0.702 – 0.705 |

Entidades con mayor número de registros en el conjunto depurado:
México (8.87 %), Nuevo León (6.89 %), Veracruz (6.86 %), Jalisco (6.37 %), Guanajuato (4.71 %).

## Cómo reproducir

```bash
pip install pandas scikit-learn matplotlib
python 8_descargar_datos_sniiv.py     # descarga db_sniiv/ (~300 MB, no versionado)
python reproducir_pipeline.py         # -> resultados_reproduccion.json y datasets
python generar_figuras_v2.py          # -> figuras_v2/ (5 figuras a 300 dpi)
```

## Archivos de esta reproducción

| Archivo | Contenido |
|---|---|
| `8_descargar_datos_sniiv.py` | Descarga los archivos anuales del SNIIV |
| `reproducir_pipeline.py` | Depuración, agregación, modelos y validación cruzada |
| `generar_figuras_v2.py` | Genera las 5 figuras del artículo |
| `resultados_reproduccion.json` | Todas las cifras y métricas reportadas arriba |
| `SNIIV_2016_2025_AGRUPADO_REPRO.csv` | Conjunto agregado usado para el modelado |
| `figuras_v2/` | Figuras 1 a 5 en PNG a 300 dpi |
| `mexico_states.json` | Contornos estatales para la Figura 3 (fuente: proyecto público `angelnmara/geojson`) |
