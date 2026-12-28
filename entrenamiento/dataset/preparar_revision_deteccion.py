"""Crea una sesión nueva trazable desde el snapshot, sin recortes ni inferencia."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from .anotaciones import VERSION, validar_anotacion
from .propuestas_sam import escribir_atomico
from .rutas_seguras import ruta_contenida, ruta_local, ruta_relativa, salida_nueva_local

SNAPSHOT = Path("data/depuracion_revision_humana_20261103/dataset")


def sha256(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def leer_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def validar_exclusiones(base: Path, filas: list[dict]) -> None:
    """Las exclusiones del snapshot no son candidatas a revisión."""
    for nombre, campo in (("excluidos.csv", "anotacion"), ("exclusiones.csv", "imagen")):
        with ruta_contenida(base, Path(nombre)).open(encoding="utf-8-sig", newline="") as f:
            excluidos = list(csv.DictReader(f))
        valores = {r[campo] for r in excluidos if r.get(campo)}
        for fila in filas:
            if campo == "imagen":
                candidatos = {fila["imagen"]}
            else:
                anotacion = Path(fila["etiqueta_original"]).name
                candidatos = {anotacion, anotacion.removeprefix("foto_"),
                              anotacion.removeprefix("video_")}
            if candidatos & valores:
                raise ValueError("El manifiesto reintroduce una imagen excluida")


def cargar_sesion(base: Path) -> dict:
    base = ruta_local(base)
    datos = leer_json(ruta_contenida(base, Path("sesion_revision.json")))
    if datos.get("version") != VERSION or datos.get("tipo") != "revision_localizaciones":
        raise ValueError("Sesión incompatible")
    if not datos.get("imagenes"):
        raise ValueError("Sesión vacía")
    vistos = set()
    for entrada in datos["imagenes"]:
        rel = ruta_relativa(entrada["anotacion"], "anotacion")
        if rel.parts[0] != "anotaciones" or rel.suffix != ".json":
            raise ValueError("Anotación fuera de anotaciones/")
        ruta_contenida(base, rel)
        if rel.as_posix().casefold() in vistos:
            raise ValueError("Anotación duplicada")
        vistos.add(rel.as_posix().casefold())
        raiz = ruta_local(Path(datos["raices"][entrada["tipo_origen"]]))
        fuente = ruta_contenida(raiz, ruta_relativa(entrada["fuente_relativa"], "fuente"))
        if fuente.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            raise ValueError("Formato de fuente no admitido")
    return datos


def fuente_sesion(sesion: dict, entrada: dict) -> Path:
    raiz = ruta_local(Path(sesion["raices"][entrada["tipo_origen"]]))
    return ruta_contenida(raiz, ruta_relativa(entrada["fuente_relativa"], "fuente"))


def verificar_fuente(sesion: dict, entrada: dict) -> Path:
    ruta = fuente_sesion(sesion, entrada)
    if not entrada.get("sha256_fuente") or not ruta.is_file():
        raise ValueError("Fuente completa ausente/no vinculada; revisión bloqueada")
    if sha256(ruta) != entrada["sha256_fuente"]:
        raise ValueError("Fuente completa modificada; revisión bloqueada")
    return ruta


def preparar(origen: Path, salida: Path, fotos: Path, frames: Path) -> dict:
    origen = ruta_local(origen)
    salida = salida_nueva_local(salida)
    if not origen.is_dir() or salida.is_relative_to(origen):
        raise ValueError("Origen inválido o salida dentro del origen")
    raices = {"foto": str(ruta_local(fotos)), "video": str(ruta_local(frames))}
    with ruta_contenida(origen, Path("manifiesto.csv")).open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        raise ValueError("Manifiesto vacío")
    validar_exclusiones(origen, filas)
    por_anotacion: dict[str, list[dict]] = {}
    for fila in filas:
        rel = ruta_relativa(fila["etiqueta_original"], "etiqueta_original")
        if rel.parts[0] != "anotaciones" or len(rel.parts) != 2 or rel.suffix != ".json":
            raise ValueError("Se requiere snapshot con anotaciones/ relativas")
        por_anotacion.setdefault(rel.as_posix(), []).append(fila)
    entradas, anotaciones = [], {}
    for nombre, grupo in por_anotacion.items():
        ruta = ruta_contenida(origen, Path(nombre))
        datos = leer_json(ruta)
        validar_anotacion(datos)
        if datos.get("version", 1) >= VERSION:
            raise ValueError("Se requiere snapshot histórico, no una revisión v3")
        indices = [int(f["objeto"]) for f in grupo]
        if sorted(indices) != list(range(len(datos["objetos"]))):
            raise ValueError("Snapshot sin correspondencia exacta de objetos")
        if any(f["clase"] != datos["objetos"][int(f["objeto"])]["clase"] for f in grupo):
            raise ValueError("Clase del manifiesto distinta de anotación")
        fila = grupo[0]
        if any((f["tipo_origen"], f["origen"], f["imagen"]) !=
               (fila["tipo_origen"], fila["origen"], fila["imagen"]) for f in grupo):
            raise ValueError("Fuentes ambiguas para anotación")
        tipo = fila["tipo_origen"]
        if tipo not in raices:
            raise ValueError("Tipo de fuente inválido")
        relativa = fila["origen"] if tipo == "foto" else datos["imagen"]
        fuente = ruta_contenida(Path(raices[tipo]), ruta_relativa(relativa, "fuente"))
        if fuente.name != datos["imagen"]:
            raise ValueError("Nombre de fuente incompatible")
        entradas.append(dict(anotacion=nombre, tipo_origen=tipo, fuente_relativa=relativa,
                             sha256_fuente=sha256(fuente) if fuente.is_file() else None,
                             sha256_anotacion=sha256(ruta)))
        nueva = copy.deepcopy(datos)
        nueva.update(version=VERSION, estado="pendiente", exhaustividad_confirmada=False,
                     instancias_ambiguas=False,
                     procedencia=dict(snapshot=str(ruta), sha256=sha256(ruta),
                                      estado_original=datos.get("estado"),
                                      indices_originales=list(range(len(datos["objetos"])))))
        for i, o in enumerate(nueva["objetos"]):
            o["revision"] = "pendiente"
            o["indice_original"] = i
        validar_anotacion(nueva)
        anotaciones[nombre] = nueva
    sesion = dict(version=VERSION, tipo="revision_localizaciones", snapshot=str(origen),
                  raices=raices, imagenes=entradas, entrenamiento_habilitado=False)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".revision-", dir=salida.parent) as tmp:
        staging = Path(tmp) / "publicacion"
        staging.mkdir()
        for nombre, nueva in anotaciones.items():
            rel = Path(nombre)
            escribir_atomico(staging / rel, nueva, nueva=True)
            historico = staging / "historicos" / rel
            historico.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ruta_contenida(origen, rel), historico)
            if sha256(historico) != nueva["procedencia"]["sha256"]:
                raise OSError("Snapshot cambió durante la copia")
        controles = {}
        for nombre in ("manifiesto.csv", "excluidos.csv", "exclusiones.csv"):
            ruta = ruta_contenida(origen, Path(nombre))
            if not ruta.is_file():
                raise FileNotFoundError(f"Falta control histórico: {nombre}")
            shutil.copyfile(ruta, staging / nombre)
            controles[nombre] = sha256(ruta)
            if sha256(staging / nombre) != controles[nombre]:
                raise OSError("Control histórico cambió durante copia")
        sesion["controles_sha256"] = controles
        escribir_atomico(staging / "sesion_revision.json", sesion, nueva=True)
        cargar_sesion(staging)
        # Windows: rename falla si otro proceso publicó el destino, no lo sustituye.
        if salida.exists():
            raise FileExistsError("La sesión de destino apareció durante la preparación")
        os.rename(staging, salida)
    return dict(imagenes=len(entradas),
                fuentes_ausentes=sum(e["sha256_fuente"] is None for e in entradas))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--origen", type=Path, default=SNAPSHOT)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--fotos", type=Path, default=Path("entrenamiento/datos_originales/AZULEJOS"))
    p.add_argument("--frames", type=Path, default=Path("data/frames_etiquetar"))
    a = p.parse_args()
    print(json.dumps(preparar(a.origen, a.salida, a.fotos, a.frames)))


if __name__ == "__main__":
    main()
