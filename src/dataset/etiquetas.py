"""Lectura de anotaciones Pascal VOC y correspondencia de etiquetas a bueno/defectuoso."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

BUENO = "bueno"
DEFECTUOSO = "defectuoso"

# Las etiquetas no listadas quedan como "revisar" hasta decidirlas.
MAPA_CLASES = {
    "bueno": BUENO,
    "roto_entero": DEFECTUOSO,
    "1_1_pieza": DEFECTUOSO,
    "1_3_pieza": DEFECTUOSO,
    "2_3_pieza": DEFECTUOSO,
    "pack_1-1": DEFECTUOSO,
    "suelto_1": DEFECTUOSO,
}
REVISAR = "revisar"


@dataclass(frozen=True)
class Objeto:
    nombre: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def clase(self) -> str:
        return MAPA_CLASES.get(self.nombre, REVISAR)


@dataclass(frozen=True)
class Anotacion:
    ancho: int
    alto: int
    objetos: list[Objeto]


def leer_xml(ruta: Path) -> Anotacion:
    raiz = ET.parse(ruta).getroot()
    tamano = raiz.find("size")
    ancho = int(tamano.findtext("width", "0"))
    alto = int(tamano.findtext("height", "0"))
    objetos = []
    for obj in raiz.findall("object"):
        caja = obj.find("bndbox")
        objetos.append(
            Objeto(
                nombre=(obj.findtext("name") or "").strip(),
                xmin=int(float(caja.findtext("xmin"))),
                ymin=int(float(caja.findtext("ymin"))),
                xmax=int(float(caja.findtext("xmax"))),
                ymax=int(float(caja.findtext("ymax"))),
            )
        )
    return Anotacion(ancho, alto, objetos)


def buscar_imagen(ruta_xml: Path) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".JPG"):
        candidata = ruta_xml.with_suffix(ext)
        if candidata.exists():
            return candidata
    return None
