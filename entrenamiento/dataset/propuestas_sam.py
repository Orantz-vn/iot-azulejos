"""Persistencia separada de propuestas SAM; nunca son etiquetas humanas."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from entrenamiento.dataset.mascaras_sam import mascara_objeto


def escribir_atomico(ruta: Path, datos: dict, *, nueva: bool = False) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fd, nombre = tempfile.mkstemp(prefix=".sam-", suffix=".tmp", dir=ruta.parent)
    temporal = Path(nombre)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as archivo:
            json.dump(datos, archivo, ensure_ascii=False, indent=1, allow_nan=False)
            archivo.flush()
            os.fsync(archivo.fileno())
        if nueva:
            # Publicación atómica sin sustituir una propuesta/revisión existente.
            os.link(temporal, ruta)
        else:
            temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


def validar_propuesta(datos: dict, entrada, forma: tuple[int, int]) -> None:
    from .anotaciones import validar_anotacion

    validar_anotacion(datos)
    if (datos.get("version") != 1 or datos.get("tipo") != "propuesta_sam"
            or datos.get("id") != entrada.identificador
            or datos.get("origen") != entrada.fuente
            or datos.get("imagen") != entrada.ruta.name
            or (datos.get("alto"), datos.get("ancho")) != forma):
        raise ValueError("Propuesta incompatible con el original")
    for objeto in datos["objetos"]:
        if objeto.get("revision") not in ("pendiente", "aceptada"):
            raise ValueError("Estado de revisión de objeto no válido")
        if objeto.get("clase") not in ("bueno", "defectuoso"):
            raise ValueError("Clase de propuesta no válida")
        if not mascara_objeto(objeto, forma).any():
            raise ValueError("Máscara de propuesta vacía")
