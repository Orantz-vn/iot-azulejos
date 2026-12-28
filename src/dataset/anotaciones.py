"""Contrato local de localización v3; no infiere evidencia de los históricos."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .mascaras_sam import mascara_objeto
from .rutas_seguras import ruta_contenida, ruta_local

VERSION = 3
ATRIBUTOS = {"estado_evaluacion", "integridad_visible"}


def validar_diagnostico(objeto: dict) -> None:
    if "clase" not in objeto:
        raise ValueError("Clase explícita requerida (null si no evaluable)")
    estado = objeto.get("estado_evaluacion")
    clase = objeto.get("clase")
    integridad = objeto.get("integridad_visible")
    if integridad not in ("completa", "incompleta", "no_determinada"):
        raise ValueError("Integridad visible explícita requerida")
    if estado == "no_evaluable":
        if clase is not None:
            raise ValueError("No evaluable exige clase null")
    elif estado == "evaluable":
        if clase not in ("bueno", "defectuoso"):
            raise ValueError("Evaluable exige clase bueno/defectuoso")
        if clase == "bueno" and integridad != "completa":
            raise ValueError("Bueno exige integridad completa")
    else:
        raise ValueError("Estado de evaluación inválido")


def diagnosticar(objeto: dict, clase: str | None, integridad: str) -> dict:
    nuevo = copy.deepcopy(objeto)
    nuevo.update(clase=clase, integridad_visible=integridad,
                 estado_evaluacion="no_evaluable" if clase is None else "evaluable",
                 revision="aceptada")
    validar_diagnostico(nuevo)
    return nuevo


def validar_anotacion(datos: dict) -> None:
    if not isinstance(datos, dict):
        raise ValueError("Anotación debe ser un objeto JSON")
    version = datos.get("version", 1)
    if type(version) is not int or version not in (1, 2, VERSION):
        raise ValueError("Versión de anotación incompatible")
    if version != VERSION:
        if "exhaustividad_confirmada" in datos or any(
            ATRIBUTOS & o.keys() for o in datos.get("objetos", [])
        ):
            raise ValueError("Atributos v3 en anotación histórica incompatible")
        return  # Lectura, nunca recertificación ni mutación.
    alto, ancho = datos.get("alto"), datos.get("ancho")
    if any(type(n) is not int or n <= 0 for n in (alto, ancho)):
        raise ValueError("Dimensiones inválidas")
    if type(datos.get("exhaustividad_confirmada")) is not bool:
        raise ValueError("Exhaustividad explícita requerida")
    if datos.get("estado") not in ("pendiente", "aceptada", "revisada", "descartada"):
        raise ValueError("Estado de trabajo inválido")
    if not isinstance(datos.get("objetos"), list):
        raise ValueError("Lista de objetos requerida")
    pendientes = False
    for objeto in datos["objetos"]:
        if not isinstance(objeto, dict):
            raise ValueError("Objeto anotado inválido")
        caja = [objeto.get(k) for k in ("xmin", "ymin", "xmax", "ymax")]
        if any(type(n) is not int for n in caja):
            raise ValueError("Caja entera requerida")
        x1, y1, x2, y2 = caja
        if not (0 <= x1 < x2 <= ancho and 0 <= y1 < y2 <= alto):
            raise ValueError("Caja fuera de límites")
        if "mascara" not in objeto and "poligono" in objeto:
            puntos = np.asarray(objeto["poligono"])
            if (puntos.ndim != 2 or puntos.shape[1] != 2 or len(puntos) < 3
                    or not np.issubdtype(puntos.dtype, np.integer)
                    or (puntos < 0).any() or (puntos[:, 0] >= ancho).any()
                    or (puntos[:, 1] >= alto).any()):
                raise ValueError("Polígono inválido")
        mask = mascara_objeto(objeto, (alto, ancho))
        ys = np.flatnonzero(mask.any(axis=1))
        xs = np.flatnonzero(mask.any(axis=0))
        if not len(xs):
            raise ValueError("Máscara vacía")
        ajustada = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]
        # RLE es exacto; el polígono legado es un contorno aproximado que debe
        # estar contenido, sin modificar ni recalcular su caja histórica.
        contenida = x1 <= ajustada[0] and y1 <= ajustada[1] and x2 >= ajustada[2] and y2 >= ajustada[3]
        if ("mascara" in objeto and caja != ajustada) or not contenida:
            raise ValueError("Máscara/caja inconsistente (máximos exclusivos)")
        if not (ATRIBUTOS & objeto.keys()) and objeto.get("revision") == "pendiente":
            pendientes = True  # Importado, sin atribuir diagnóstico nuevo.
        else:
            validar_diagnostico(objeto)
            if objeto.get("revision") != "aceptada":
                raise ValueError("Revisión de objeto inválida")
    if datos["exhaustividad_confirmada"] and (
        pendientes or datos.get("instancias_ambiguas", False)
        or datos["estado"] == "descartada"
    ):
        raise ValueError("Exhaustividad incompatible con revisión pendiente/ambigua/descarte")


def rechazar_datos_clasificacion(datos: dict) -> None:
    validar_anotacion(datos)
    if datos.get("version", 1) == VERSION:
        raise ValueError("Esquema de localización v3 incompatible con clasificación histórica")


def rechazar_filas_clasificacion(filas: list[dict]) -> None:
    for fila in filas:
        if (ATRIBUTOS | {"exhaustividad_confirmada", "version_anotacion"}) & fila.keys():
            raise ValueError("Manifiesto de localización incompatible con clasificación histórica")
        if "version" in fila and fila["version"] not in ("1", "2"):
            raise ValueError("Versión de manifiesto incompatible con clasificación histórica")


def rechazar_clasificacion(base: Path) -> None:
    """Preflight antes de escribir salida, incluso si las filas dicen bueno."""
    base = ruta_local(base)
    if (base / "sesion_revision.json").exists() or (base.parent / "sesion_revision.json").exists():
        raise ValueError("Sesión de localización incompatible con clasificación histórica")
    directorio = base / "anotaciones" if (base / "anotaciones").is_dir() else base
    for ruta in directorio.glob("*.json"):
        datos = json.loads(ruta_contenida(directorio, ruta.relative_to(directorio)).read_text(encoding="utf-8"))
        # Los directorios históricos pueden incluir JSON auxiliares.
        if "objetos" in datos or "version" in datos:
            rechazar_datos_clasificacion(datos)
