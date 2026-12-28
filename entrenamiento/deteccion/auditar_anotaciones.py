"""Audita estructura/procedencia de la revisión v3, nunca habilita entrenamiento."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from entrenamiento.dataset.anotaciones import VERSION, validar_anotacion
from entrenamiento.dataset.preparar_revision_deteccion import cargar_sesion, leer_json, sha256, verificar_fuente
from entrenamiento.dataset.rutas_seguras import ruta_contenida, ruta_local, ruta_relativa


def auditar(base: Path) -> dict:
    base = ruta_local(base)
    sesion = cargar_sesion(base)
    informe = dict(imagenes=len(sesion["imagenes"]), localizaciones=0, evaluables=0,
                   buenos=0, defectuosos=0, no_evaluables=0, historicos_pendientes=0,
                   exhaustividad_confirmada=0, vacias_confirmadas=0,
                   fuentes_ausentes=0, imagenes_bloqueadas=0, errores=[],
                   entrenamiento_habilitado=False,
                   limitacion="Declaraciones humanas, no certificación visual ni dataset entrenable")
    for nombre, digest in sesion["controles_sha256"].items():
        ruta = ruta_contenida(base, ruta_relativa(nombre, "control"))
        if not ruta.is_file() or sha256(ruta) != digest:
            informe["errores"].append(f"Control histórico alterado/ausente: {nombre}")
    esperadas = {e["anotacion"] for e in sesion["imagenes"]}
    presentes = {p.relative_to(base).as_posix() for p in (base / "anotaciones").glob("*.json")}
    if presentes != esperadas:
        informe["errores"].append("Inventario de anotaciones distinto del snapshot")
    for entrada in sesion["imagenes"]:
        nombre = entrada["anotacion"]
        bloqueada = False
        fuente_valida = False
        try:
            verificar_fuente(sesion, entrada)
            fuente_valida = True
        except ValueError:
            informe["fuentes_ausentes"] += 1
            informe["errores"].append(f"{nombre}: fuente ausente/modificada/no vinculada")
            bloqueada = True
        try:
            rel = ruta_relativa(nombre, "anotacion")
            datos = leer_json(ruta_contenida(base, rel))
            validar_anotacion(datos)
            if datos.get("version") != VERSION:
                raise ValueError("Anotación no v3")
            historico = ruta_contenida(base, Path("historicos") / rel)
            digest = entrada["sha256_anotacion"]
            if sha256(historico) != digest or datos["procedencia"]["sha256"] != digest:
                raise ValueError("Procedencia histórica alterada")
            original = leer_json(historico)
            if (datos["imagen"], datos["alto"], datos["ancho"]) != (
                original["imagen"], original["alto"], original["ancho"]
            ):
                raise ValueError("Identidad/dimensiones distintas del snapshot")
            for o in datos["objetos"]:
                informe["localizaciones"] += 1
                if o.get("revision") == "pendiente" or "estado_evaluacion" not in o:
                    informe["historicos_pendientes"] += 1
                    bloqueada = True
                elif o["estado_evaluacion"] == "no_evaluable":
                    informe["no_evaluables"] += 1
                else:
                    informe["evaluables"] += 1
                    informe["buenos" if o["clase"] == "bueno" else "defectuosos"] += 1
            if datos["exhaustividad_confirmada"]:
                informe["exhaustividad_confirmada"] += 1
                if fuente_valida and not datos["objetos"]:
                    informe["vacias_confirmadas"] += 1
            else:
                bloqueada = True
            if datos["estado"] == "descartada" or datos.get("instancias_ambiguas"):
                bloqueada = True
        except (ValueError, KeyError, TypeError, OSError) as error:
            informe["errores"].append(f"{nombre}: {error}")
            bloqueada = True
        informe["imagenes_bloqueadas"] += int(bloqueada)
    # Incluso una revisión exhaustiva necesita QA y estrategia de exportación aprobada.
    return informe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sesion", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(auditar(a.sesion), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
