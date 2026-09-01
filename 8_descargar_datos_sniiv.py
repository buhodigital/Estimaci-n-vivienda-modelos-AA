# -*- coding: utf-8 -*-
"""
Descarga los archivos anuales de financiamientos del SNIIV (2013-2025) en
db_sniiv/, que es la entrada de reproducir_pipeline.py.

Los archivos no se versionan en el repositorio porque suman cerca de 300 MB y
son datos públicos que la SEDATU republica periódicamente. Este script resuelve
la URL vigente de cada año a través de la API del portal de datos abiertos.

Uso:  python 8_descargar_datos_sniiv.py
"""
import json
import urllib.request
from pathlib import Path

BASE = Path(__file__).parent
DESTINO = BASE / "db_sniiv"
DESTINO.mkdir(exist_ok=True)

API = "https://sniiv.sedatu.gob.mx/api/ReporteAPI/GetDocumentoAnio/2/{anio}/1"
AGENTE = {"User-Agent": "Mozilla/5.0"}


def url_del_anio(anio):
    pet = urllib.request.Request(API.format(anio=anio), headers=AGENTE)
    with urllib.request.urlopen(pet, timeout=60) as r:
        return json.load(r)["documento"]


def main():
    for anio in range(2013, 2026):
        salida = DESTINO / f"{anio}.csv"
        if salida.exists():
            print(f"{anio}: ya existe, se omite")
            continue
        url = url_del_anio(anio)
        pet = urllib.request.Request(url, headers=AGENTE)
        with urllib.request.urlopen(pet, timeout=600) as r, open(salida, "wb") as f:
            f.write(r.read())
        print(f"{anio}: {salida.stat().st_size / 1e6:.1f} MB")
    print("\nDescarga completa en", DESTINO)
    print("NOTA: el encabezado de 2013 trae 'minicipio' en vez de 'municipio';")
    print("reproducir_pipeline.py lo normaliza automaticamente.")


if __name__ == "__main__":
    main()
