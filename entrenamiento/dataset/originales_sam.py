"""Manifiesto local de originales autorizados; no copia ni decodifica fotos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from entrenamiento.dataset.etiquetas import buscar_imagen
from entrenamiento.dataset.inventario import CARPETAS_CON_XML


@dataclass(frozen=True)
class EntradaImagen:
    ruta: Path
    identificador: str
    fuente: str | None = None


def identificador(foto: str) -> str:
    return "foto_" + hashlib.sha256(foto.encode("utf-8")).hexdigest()


def validar_original(raiz: Path, foto: str) -> Path:
    relativa = Path(foto)
    if relativa.is_absolute() or ".." in relativa.parts or not relativa.parts:
        raise ValueError("Ruta de original no válida")
    if relativa.parts[0] not in CARPETAS_CON_XML:
        raise ValueError("Fuente no autorizada para originales SAM")
    ruta = (raiz / relativa).resolve()
    base = (raiz / relativa.parts[0]).resolve()
    if not base.is_relative_to(raiz.resolve()) or not ruta.is_relative_to(base):
        raise ValueError("Original fuera de la fuente autorizada")
    xml = ruta.with_suffix(".xml")
    if not xml.resolve().is_relative_to(base):
        raise ValueError("XML fuera de la fuente autorizada")
    pareja = buscar_imagen(xml) if xml.is_file() else None
    if pareja is None or pareja.resolve() != ruta or not ruta.is_file():
        raise ValueError("Original sin pareja XML válida")
    return ruta


def preparar(inventario: Path, raiz: Path, salida: Path) -> int:
    fotos: set[str] = set()
    with inventario.open(encoding="utf-8-sig", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            if fila["carpeta"] not in CARPETAS_CON_XML:
                continue
            foto = Path(fila["foto"]).as_posix()
            if Path(foto).parts[0] != fila["carpeta"]:
                raise ValueError("La carpeta del inventario no coincide con la foto")
            validar_original(raiz, foto)
            fotos.add(foto)
    if not fotos:
        raise ValueError("El inventario no contiene originales autorizados con XML")
    datos = {
        "version": 1,
        "tipo": "originales_xml",
        "raiz": Path(os.path.relpath(raiz.resolve(), salida.parent.resolve())).as_posix(),
        "imagenes": [{"id": identificador(f), "foto": f} for f in sorted(fotos)],
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    temporal = salida.with_suffix(salida.suffix + ".tmp")
    temporal.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    temporal.replace(salida)
    return len(fotos)


def cargar_manifiesto(ruta: Path) -> list[EntradaImagen]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    if datos.get("version") != 1 or datos.get("tipo") != "originales_xml":
        raise ValueError("Manifiesto de originales no compatible")
    raiz = (ruta.parent / datos["raiz"]).resolve()
    entradas = []
    vistos = set()
    for fila in datos["imagenes"]:
        foto = fila["foto"]
        clave = identificador(foto)
        if fila["id"] != clave or clave in vistos:
            raise ValueError("Identificador duplicado o incoherente en manifiesto")
        vistos.add(clave)
        entradas.append(EntradaImagen(validar_original(raiz, foto), clave, foto))
    if not entradas:
        raise ValueError("Manifiesto vacío")
    return entradas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventario", type=Path, default=Path("data/inventario.csv"))
    parser.add_argument("--origen", type=Path, default=Path("entrenamiento/datos_originales/AZULEJOS"))
    parser.add_argument("--salida", type=Path, default=Path("data/originales_sam/manifiesto.json"))
    args = parser.parse_args()
    cantidad = preparar(args.inventario, args.origen, args.salida)
    print(f"Manifiesto preparado: {cantidad} originales; ninguna foto copiada.")


if __name__ == "__main__":
    main()
