"""Inventario de etiquetas: empareja XML con fotos y detecta incoherencias.

Solo lee entrenamiento/datos_originales/AZULEJOS; escribe data/inventario.csv y un resumen por pantalla.
Uso (desde la raíz): python -m entrenamiento.dataset.inventario
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from builtins import print as builtins_print
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from entrenamiento.dataset.etiquetas import REVISAR, buscar_imagen, leer_xml

# AZULEJOS 2 se excluye: sus XML se descartaron por no ser fiables.
CARPETAS_CON_XML = ("AZULEJOS 1", "fotos prueba ORGANIZADAS")
CARPETAS_DESCARTADAS = ("AZULEJOS 2",)


def hash_archivo(ruta: Path) -> str:
    h = hashlib.md5()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--origen", type=Path, default=Path("entrenamiento/datos_originales/AZULEJOS"))
    p.add_argument("--salida", type=Path, default=Path("data/inventario.csv"))
    args = p.parse_args()

    filas = []
    xml_sin_foto = []
    fotos_sin_xml = []
    desajuste_tamano = []
    xml_sin_objetos = []

    for carpeta in CARPETAS_CON_XML:
        base = args.origen / carpeta
        xmls = sorted(base.rglob("*.xml"))
        con_xml = set()
        for ruta_xml in xmls:
            foto = buscar_imagen(ruta_xml)
            if foto is None:
                xml_sin_foto.append(ruta_xml)
                continue
            con_xml.add(foto)
            anot = leer_xml(ruta_xml)
            if not anot.objetos:
                xml_sin_objetos.append(ruta_xml)
            img = cv2.imread(str(foto))
            if img is None:
                desajuste_tamano.append((foto, "no se pudo leer"))
                continue
            alto_real, ancho_real = img.shape[:2]
            if (ancho_real, alto_real) != (anot.ancho, anot.alto):
                desajuste_tamano.append(
                    (foto, f"xml {anot.ancho}x{anot.alto} vs real {ancho_real}x{alto_real}")
                )
            for obj in anot.objetos:
                filas.append(
                    {
                        "carpeta": carpeta,
                        "foto": str(foto.relative_to(args.origen)),
                        "etiqueta_original": obj.nombre,
                        "clase": obj.clase,
                        "xmin": obj.xmin,
                        "ymin": obj.ymin,
                        "xmax": obj.xmax,
                        "ymax": obj.ymax,
                        "foto_ancho": ancho_real,
                        "foto_alto": alto_real,
                        "md5": hash_archivo(foto),
                    }
                )
        for foto in sorted(base.rglob("*.jpg")):
            if foto not in con_xml:
                fotos_sin_xml.append(foto)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    informe: list[str] = []

    def print(*partes: object) -> None:  # noqa: A001 - duplica la salida en el informe
        linea = " ".join(str(x) for x in partes)
        informe.append(linea)
        builtins_print(linea)

    print(f"Objetos anotados: {len(filas)} en {len({f['foto'] for f in filas})} fotos")
    print("\nPor etiqueta original y clase:")
    for (etiq, clase), n in sorted(Counter((f["etiqueta_original"], f["clase"]) for f in filas).items()):
        print(f"  {etiq:<14} -> {clase:<11} {n}")
    print("\nPor carpeta y clase:")
    for (carp, clase), n in sorted(Counter((f["carpeta"], f["clase"]) for f in filas).items()):
        print(f"  {carp:<28} {clase:<11} {n}")

    por_hash = defaultdict(set)
    for f in filas:
        por_hash[f["md5"]].add(f["foto"])
    duplicadas = {h: s for h, s in por_hash.items() if len(s) > 1}
    print(f"\nFotos anotadas duplicadas (mismo contenido): {len(duplicadas)} grupos")
    for s in list(duplicadas.values())[:5]:
        print("  ", sorted(s))

    print(f"\nXML sin foto: {len(xml_sin_foto)}")
    for r in xml_sin_foto[:5]:
        print("  ", r)
    print(f"XML sin objetos: {len(xml_sin_objetos)}")
    print(f"Fotos sin XML (en carpetas con XML): {len(fotos_sin_xml)}")
    by_c = Counter(str(x.parent.relative_to(args.origen)) for x in fotos_sin_xml)
    for c, n in sorted(by_c.items()):
        print(f"   {c}: {n}")
    print(f"Desajuste de tamaño XML/foto: {len(desajuste_tamano)}")
    for r in desajuste_tamano[:5]:
        print("  ", r)
    print(f"Objetos con etiqueta sin clasificar ('{REVISAR}'): "
          f"{sum(1 for f in filas if f['clase'] == REVISAR)}")
    print(f"\nCarpetas descartadas (no leídas): {', '.join(CARPETAS_DESCARTADAS)}")
    args.salida.with_name("informe_inventario.txt").write_text("\n".join(informe), encoding="utf-8")


if __name__ == "__main__":
    main()
