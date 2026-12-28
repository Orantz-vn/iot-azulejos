"""Copia un dataset existente a particiones fijadas por grupo y procedencia.

Uso desde la raíz del proyecto:
    python -m entrenamiento.dataset.repartir_dataset_explicito
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2

from .rutas_seguras import ruta_contenida, ruta_relativa as _ruta_relativa, salida_nueva_local
from .anotaciones import rechazar_clasificacion, rechazar_filas_clasificacion

CLASES = {"bueno", "defectuoso"}
VIDEOS_TRAIN = {"VID_20200604_045604.mp4", "video(1).avi"}
VIDEOS_VALIDACION = {
    "VID_20200604_020543.mp4",
    "VID_20200604_020657.mp4",
    "VID_20200604_020755.mp4",
    "video(6).avi",
    "video(7).avi",
}
COLUMNAS_REQUERIDAS = {
    "recorte", "clase", "video", "imagen", "objeto", "particion",
    "tipo_origen", "origen", "etiqueta_original",
}


def _sha256(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _leer_y_validar(origen: Path) -> tuple[list[dict[str, str]], dict[str, Path], dict[str, str]]:
    rechazar_clasificacion(origen)
    manifiesto = ruta_contenida(origen, Path("manifiesto.csv"))
    directorio_crops = ruta_contenida(origen, Path("crops"))
    directorio_anotaciones = ruta_contenida(origen, Path("anotaciones"))
    ruta_contenida(origen, Path("excluidos.csv"))
    if not manifiesto.is_file() or not directorio_crops.is_dir() or not directorio_anotaciones.is_dir():
        raise ValueError(f"Dataset incompleto: se requieren manifiesto.csv, crops/ y anotaciones/: {origen}")

    with manifiesto.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        if lector.fieldnames is None or not COLUMNAS_REQUERIDAS.issubset(lector.fieldnames):
            raise ValueError("El manifiesto no contiene todas las columnas requeridas.")
        filas = list(lector)
    rechazar_filas_clasificacion(filas)
    if not filas:
        raise ValueError("El manifiesto está vacío.")

    rutas_crops: dict[str, Path] = {}
    filas_por_anotacion: dict[str, list[dict[str, str]]] = defaultdict(list)
    hashes: dict[str, set[str]] = defaultdict(set)
    grupos: dict[str, set[str]] = defaultdict(set)
    videos_presentes: set[str] = set()

    for fila in filas:
        if any(not fila.get(campo) for campo in COLUMNAS_REQUERIDAS):
            raise ValueError(f"Fila incompleta en el manifiesto: {fila!r}")
        if fila["clase"] not in CLASES:
            raise ValueError(f"Clase no válida: {fila['clase']!r}")
        if fila["tipo_origen"] not in {"foto", "video"}:
            raise ValueError(f"tipo_origen no válido: {fila['tipo_origen']!r}")

        relativa = _ruta_relativa(fila["recorte"], "recorte")
        if relativa.parts[0] != "crops" or relativa.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Recorte fuera de crops/ o con formato no permitido: {fila['recorte']!r}")
        if fila["recorte"] in rutas_crops:
            raise ValueError(f"Recorte repetido en el manifiesto: {fila['recorte']}")
        ruta_crop = ruta_contenida(origen, relativa)
        if not ruta_crop.is_file():
            raise FileNotFoundError(f"Falta el recorte: {fila['recorte']}")
        imagen = cv2.imread(str(ruta_crop), cv2.IMREAD_COLOR)
        if imagen is None:
            raise ValueError(f"Recorte ilegible: {fila['recorte']}")
        if imagen.shape[:2] != (224, 224):
            raise ValueError(f"El recorte no es 224x224: {fila['recorte']} ({imagen.shape[1]}x{imagen.shape[0]})")

        if fila["tipo_origen"] == "foto":
            if not fila["video"].startswith("fotos:"):
                raise ValueError(f"Grupo de foto inválido: {fila['video']!r}")
            particion = "train"
        else:
            videos_presentes.add(fila["video"])
            if fila["video"] in VIDEOS_TRAIN:
                particion = "train"
            elif fila["video"] in VIDEOS_VALIDACION:
                particion = "validacion"
            else:
                raise ValueError(f"Vídeo fuera del reparto aprobado: {fila['video']!r}")

        fila["particion"] = particion
        grupos[fila["video"]].add(particion)
        digest = _sha256(ruta_crop)
        hashes[digest].add(particion)
        rutas_crops[fila["recorte"]] = ruta_crop

        nombre_imagen = _ruta_relativa(fila["imagen"], "imagen")
        if nombre_imagen.name != fila["imagen"] or nombre_imagen.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Nombre de imagen inválido: {fila['imagen']!r}")
        ruta_anotacion = ruta_contenida(
            origen, Path("anotaciones") / nombre_imagen.with_suffix(".json")
        )
        if not ruta_anotacion.is_file():
            raise FileNotFoundError(f"Falta anotación para {fila['imagen']}: {ruta_anotacion.name}")
        filas_por_anotacion[ruta_anotacion.name].append(fila)

    videos_esperados = VIDEOS_TRAIN | VIDEOS_VALIDACION
    if videos_presentes != videos_esperados:
        raise ValueError(
            "Los vídeos del dataset no coinciden con el reparto aprobado; "
            f"faltan={sorted(videos_esperados - videos_presentes)}, "
            f"sobran={sorted(videos_presentes - videos_esperados)}"
        )
    grupos_cruzados = {grupo: particiones for grupo, particiones in grupos.items()
                       if len(particiones) != 1}
    if grupos_cruzados:
        raise ValueError(f"Hay grupos repartidos entre particiones: {grupos_cruzados}")
    hashes_cruzados = [digest for digest, particiones in hashes.items() if len(particiones) != 1]
    if hashes_cruzados:
        raise ValueError(
            "Duplicados exactos presentes en más de una partición; se cancela el reparto "
            f"({len(hashes_cruzados)} SHA-256 en conflicto)."
        )

    for nombre, filas_anotacion in filas_por_anotacion.items():
        ruta = ruta_contenida(origen, Path("anotaciones") / nombre)
        try:
            datos = json.loads(ruta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Anotación inválida: {nombre}") from error
        if datos.get("estado") != "aceptada":
            raise ValueError(f"Anotación no aceptada o pendiente: {nombre}")
        objetos = datos.get("objetos")
        if not isinstance(objetos, list):
            raise ValueError(f"Lista de objetos inválida en {nombre}")
        if any(objeto.get("revision") == "pendiente" for objeto in objetos
               if isinstance(objeto, dict)):
            raise ValueError(f"Hay objetos pendientes en {nombre}")
        imagen_origen = Path(filas_anotacion[0]["origen"]).name
        if datos.get("imagen") != imagen_origen:
            raise ValueError(f"El nombre de imagen de origen de la anotación no coincide: {nombre}")

        indices = []
        for fila in filas_anotacion:
            try:
                indice = int(fila["objeto"])
            except ValueError as error:
                raise ValueError(f"Índice de objeto inválido en {fila['recorte']}") from error
            if indice < 0 or indice >= len(objetos):
                raise ValueError(f"Objeto sin anotación correspondiente en {fila['recorte']}")
            objeto = objetos[indice]
            if not isinstance(objeto, dict) or objeto.get("clase") != fila["clase"]:
                raise ValueError(f"Clase del recorte no coincide con su anotación: {fila['recorte']}")
            indices.append(indice)
        if sorted(indices) != list(range(len(objetos))):
            raise ValueError(f"No hay exactamente un recorte por objeto anotado en {nombre}")

    crops_en_disco = {
        ruta.relative_to(origen).as_posix()
        for ruta in directorio_crops.rglob("*")
        if ruta_contenida(origen, ruta.relative_to(origen)).is_file()
    }
    if crops_en_disco != set(rutas_crops):
        raise ValueError(
            "Los recortes en disco no coinciden exactamente con el manifiesto; "
            f"sin manifiesto={sorted(crops_en_disco - set(rutas_crops))[:5]}, "
            f"ausentes={sorted(set(rutas_crops) - crops_en_disco)[:5]}"
        )
    anotaciones_en_disco = {
        ruta.name for ruta in directorio_anotaciones.glob("*.json")
        if ruta_contenida(origen, ruta.relative_to(origen)).is_file()
    }
    if anotaciones_en_disco != set(filas_por_anotacion):
        raise ValueError(
            "Las anotaciones en disco no coinciden exactamente con las referenciadas; "
            f"no referenciadas={sorted(anotaciones_en_disco - set(filas_por_anotacion))[:5]}"
        )
    return filas, rutas_crops, {nombre: nombre for nombre in filas_por_anotacion}


def repartir(
    origen: Path, salida: Path, *, exigir_recuentos: bool = True
) -> dict[str, object]:
    origen = origen.resolve()
    salida = salida_nueva_local(salida)
    if not origen.is_dir():
        raise FileNotFoundError(f"No existe el dataset de entrada: {origen}")
    if salida == origen or origen in salida.parents:
        raise ValueError("La salida no puede ser el dataset de entrada ni estar dentro de él.")

    filas, rutas_crops, anotaciones = _leer_y_validar(origen)
    conteos = Counter((fila["particion"], fila["tipo_origen"], fila["clase"]) for fila in filas)
    totales = Counter(fila["particion"] for fila in filas)
    if exigir_recuentos:
        if totales != Counter({"train": 1524, "validacion": 151}):
            raise ValueError(f"Recuentos inesperados: {dict(totales)}")
        if Counter(fila["clase"] for fila in filas if fila["particion"] == "validacion") != {
            "bueno": 145, "defectuoso": 6
        }:
            raise ValueError("La validación no contiene exactamente 145 buenos y 6 defectuosos.")

    salida.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{salida.name}.", dir=salida.parent) as temporal:
        staging = Path(temporal) / salida.name
        ruta_contenida(staging, Path("anotaciones")).mkdir(parents=True)

        copia_filas = []
        for fila in filas:
            relativa_origen = fila["recorte"]
            relativa_destino = PurePosixPath(
                "crops", fila["particion"], fila["clase"],
                PurePosixPath(relativa_origen).name,
            )
            destino_crop = ruta_contenida(staging, Path(*relativa_destino.parts))
            destino_crop.parent.mkdir(parents=True, exist_ok=True)
            if destino_crop.exists():
                raise ValueError(f"Colisión de nombres de recorte al copiar: {relativa_destino}")
            fuente_crop = ruta_contenida(origen, _ruta_relativa(relativa_origen, "recorte"))
            shutil.copyfile(fuente_crop, destino_crop)
            if _sha256(rutas_crops[relativa_origen]) != _sha256(destino_crop):
                raise OSError(f"Falló la verificación de copia: {relativa_destino}")

            fila_nueva = dict(fila)
            fila_nueva["recorte"] = relativa_destino.as_posix()
            fila_nueva["etiqueta_original"] = (Path("anotaciones") / anotaciones[
                Path(fila["imagen"]).with_suffix(".json").name
            ]).as_posix()
            copia_filas.append(fila_nueva)

        for nombre in anotaciones:
            fuente = ruta_contenida(origen, Path("anotaciones") / nombre)
            destino_anotacion = ruta_contenida(staging, Path("anotaciones") / nombre)
            shutil.copyfile(fuente, destino_anotacion)
            if _sha256(fuente) != _sha256(destino_anotacion):
                raise OSError(f"Falló la verificación de copia: anotaciones/{nombre}")
        excluidos = ruta_contenida(origen, Path("excluidos.csv"))
        if excluidos.is_file():
            shutil.copyfile(excluidos, ruta_contenida(staging, Path("excluidos.csv")))

        with ruta_contenida(staging, Path("manifiesto.csv")).open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(copia_filas)

        resumen: dict[str, object] = {
            "recortes": len(copia_filas),
            "imagenes_fuente": len(anotaciones),
            "conteos": {
                f"{particion}/{tipo}/{clase}": cantidad
                for (particion, tipo, clase), cantidad in sorted(conteos.items())
            },
            "grupos": {
                grupo: next(iter(particiones))
                for grupo, particiones in sorted(
                    {grupo: {fila["particion"] for fila in filas if fila["video"] == grupo}
                     for grupo in {fila["video"] for fila in filas}}.items()
                )
            },
            "duplicados_exactos": "verificados: ningún SHA-256 cruza particiones",
            "copia": "bytes originales de recortes y anotaciones, verificados por SHA-256",
            "preprocesamiento": "sin regenerar recortes; formato validado 224x224",
            "limitacion": (
                "Validación exploratoria pequeña, con solo 6 defectuosos; no es una "
                "prueba independiente ni una validación industrial."
            ),
        }
        ruta_contenida(staging, Path("resumen.json")).write_text(
            json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        salida_nueva_local(salida)
        staging.rename(salida)
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_entrenamiento"))
    parser.add_argument(
        "--salida", type=Path,
        default=Path("data/dataset_entrenamiento_repartido_20261103"),
    )
    args = parser.parse_args()
    repartir(args.dataset, args.salida)


if __name__ == "__main__":
    main()
