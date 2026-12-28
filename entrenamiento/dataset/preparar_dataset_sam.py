"""Prepara recortes etiquetados desde fotogramas revisados con SAM.

Uso desde la raíz del proyecto:
    python -m entrenamiento.dataset.preparar_dataset_sam
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from entrenamiento.dataset.frames_video import segundos
from entrenamiento.dataset.muestreo_frames import VENTANAS
from entrenamiento.dataset.recortes import TAMANO, letterbox, recortar
from entrenamiento.dataset.anotaciones import rechazar_clasificacion

CLASES = ("bueno", "defectuoso")
FRACCION_VALIDACION = 0.2
PATRON_FOTOGRAMA = re.compile(r"^(?P<video>.+)_t(?P<segundos>\d+(?:\.\d+)?)s$")


@dataclass
class OrigenAutorizado:
    nombre: str
    todos_los_tiempos: bool = False
    tiempos_limpios: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class ObjetoEtiquetado:
    imagen: Path
    video: str
    indice: int
    clase: str
    caja: tuple[int, int, int, int]


def clave_video(nombre: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", Path(nombre).stem).strip("_")


def cargar_origenes(eventos: Path) -> dict[str, OrigenAutorizado]:
    origenes: dict[str, OrigenAutorizado] = {}

    for video in VENTANAS:
        origenes[clave_video(video)] = OrigenAutorizado(video, todos_los_tiempos=True)

    with eventos.open(encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            if fila["limpio"].strip().lower() != "si":
                continue
            clave = clave_video(fila["video"])
            origen = origenes.setdefault(clave, OrigenAutorizado(fila["video"]))
            if origen.nombre != fila["video"]:
                raise ValueError(f"Nombre de vídeo ambiguo para fotogramas: {clave}")
            origen.tiempos_limpios.add(round(segundos(fila["tiempo"]) * 100))

    return origenes


def identificar_origen(
    imagen: Path, origenes: dict[str, OrigenAutorizado]
) -> str | None:
    coincidencia = PATRON_FOTOGRAMA.fullmatch(imagen.stem)
    if coincidencia is None:
        return None

    clave = coincidencia.group("video")
    origen = origenes.get(clave)
    if origen is None:
        return None
    if origen.todos_los_tiempos:
        return origen.nombre

    centesimas = round(float(coincidencia.group("segundos")) * 100)
    return origen.nombre if centesimas in origen.tiempos_limpios else None


def leer_objetos(
    anotaciones: Path,
    fotogramas: Path,
    origenes: dict[str, OrigenAutorizado],
    *,
    solo_aceptadas: bool = False,
) -> tuple[list[ObjetoEtiquetado], list[dict[str, str]]]:
    objetos: list[ObjetoEtiquetado] = []
    excluidos: list[dict[str, str]] = []
    rechazar_clasificacion(anotaciones)

    for ruta_json in sorted(anotaciones.glob("*.json")):
        datos = json.loads(ruta_json.read_text(encoding="utf-8"))
        if solo_aceptadas and datos.get("estado") != "aceptada":
            excluidos.append({"anotacion": ruta_json.name,
                              "motivo": f"estado no aceptado: {datos.get('estado', 'sin_estado')}"})
            continue
        video = identificar_origen(ruta_json, origenes)
        if video is None:
            excluidos.append({"anotacion": ruta_json.name, "motivo": "origen no identificado como limpio"})
            continue

        ruta_imagen = fotogramas / f"{ruta_json.stem}.jpg"
        imagen = cv2.imread(str(ruta_imagen), cv2.IMREAD_COLOR)
        if imagen is None:
            excluidos.append({"anotacion": ruta_json.name, "motivo": "fotograma ausente o ilegible"})
            continue

        if datos.get("estado") in ("descartada", "pendiente"):
            excluidos.append({"anotacion": ruta_json.name, "motivo": datos["estado"]})
            continue
        alto, ancho = imagen.shape[:2]
        if datos.get("imagen") != ruta_imagen.name:
            raise ValueError(f"{ruta_json}: el nombre de imagen no coincide")
        if datos.get("ancho") != ancho or datos.get("alto") != alto:
            raise ValueError(f"{ruta_json}: dimensiones anotadas distintas del fotograma")

        for indice, objeto in enumerate(datos.get("objetos", [])):
            if solo_aceptadas and objeto.get("revision") == "pendiente":
                raise ValueError(f"{ruta_json}: objeto pendiente en imagen aceptada")
            clase = objeto.get("clase")
            if clase not in CLASES:
                raise ValueError(f"{ruta_json}: clase no válida en objeto {indice}: {clase!r}")

            caja = tuple(int(objeto[campo]) for campo in ("xmin", "ymin", "xmax", "ymax"))
            xmin, ymin, xmax, ymax = caja
            if xmin < 0 or ymin < 0 or xmax > ancho or ymax > alto or xmax <= xmin or ymax <= ymin:
                raise ValueError(f"{ruta_json}: caja fuera de límites en objeto {indice}: {caja}")

            objetos.append(ObjetoEtiquetado(ruta_imagen, video, indice, clase, caja))

    return objetos, excluidos


def dividir_por_video(
    objetos: list[ObjetoEtiquetado],
    videos_prueba: set[str] | None = None,
) -> dict[str, str]:
    por_video: dict[str, Counter[str]] = defaultdict(Counter)
    for objeto in objetos:
        por_video[objeto.video][objeto.clase] += 1

    videos = sorted(por_video)
    if len(videos) < 2:
        raise ValueError("Se necesitan al menos dos vídeos para separar train y validación.")

    videos_reservados = videos_prueba or set()
    desconocidos = videos_reservados - set(videos)
    if desconocidos:
        raise ValueError(f"Vídeos de prueba no encontrados en el dataset: {sorted(desconocidos)}")

    videos_entrenamiento_validacion = [
        video for video in videos if video not in videos_reservados
    ]
    if videos_prueba is not None:
        if not videos_reservados:
            raise ValueError("Debe indicarse al menos un vídeo para la partición de prueba.")
        conteo_prueba = Counter()
        for video in videos_reservados:
            conteo_prueba.update(por_video[video])
        clases_prueba = {clase for clase in CLASES if conteo_prueba[clase] > 0}
        if clases_prueba != set(CLASES):
            raise ValueError(
                "Los vídeos reservados para prueba deben contener ambas clases; "
                f"contienen {sorted(clases_prueba)}."
            )

    totales = Counter()
    for video in videos_entrenamiento_validacion:
        totales.update(por_video[video])
    if any(totales[clase] == 0 for clase in CLASES):
        raise ValueError(
            "Los vídeos restantes deben contener ejemplos de ambas clases para "
            "separar train y validación."
        )

    mejor: tuple[float, tuple[str, ...]] | None = None
    for cantidad in range(1, len(videos_entrenamiento_validacion)):
        for seleccion in itertools.combinations(videos_entrenamiento_validacion, cantidad):
            validacion = Counter()
            for video in seleccion:
                validacion.update(por_video[video])
            entrenamiento = totales - validacion
            if any(validacion[clase] == 0 or entrenamiento[clase] == 0 for clase in CLASES):
                continue

            n_validacion = sum(validacion.values())
            n_total = sum(totales.values())
            desviacion = abs(n_validacion / n_total - FRACCION_VALIDACION)
            desviacion += sum(
                abs(validacion[clase] / totales[clase] - FRACCION_VALIDACION)
                for clase in CLASES
            )
            candidato = (desviacion, seleccion)
            if mejor is None or candidato < mejor:
                mejor = candidato

    if mejor is None:
        raise ValueError("No es posible separar por vídeo manteniendo ambas clases en train y validación.")

    videos_validacion = set(mejor[1])
    particiones = {
        video: "validacion" if video in videos_validacion else "train"
        for video in videos_entrenamiento_validacion
    }
    particiones.update({video: "prueba" for video in videos_reservados})
    return particiones


def guardar_csv(ruta: Path, filas: list[dict[str, str]]) -> None:
    columnas = ["recorte", "clase", "video", "imagen", "objeto", "particion"]
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def preparar(
    fotogramas: Path,
    anotaciones: Path,
    eventos: Path,
    salida: Path,
    videos_prueba: set[str] | None = None,
) -> None:
    origenes = cargar_origenes(eventos)
    objetos, excluidos = leer_objetos(anotaciones, fotogramas, origenes)
    if not objetos:
        raise ValueError("No hay objetos etiquetados utilizables para preparar.")

    particiones = dividir_por_video(objetos, videos_prueba)
    manifiesto: list[dict[str, str]] = []
    totales: Counter[tuple[str, str]] = Counter()

    for objeto in objetos:
        imagen = cv2.imread(str(objeto.imagen), cv2.IMREAD_COLOR)
        if imagen is None:
            raise OSError(f"No se pudo volver a leer el fotograma: {objeto.imagen}")
        recorte = recortar(imagen, *objeto.caja)
        if recorte is None:
            raise ValueError(f"Recorte demasiado pequeño: {objeto.imagen}, objeto {objeto.indice}")

        particion = particiones[objeto.video]
        nombre = f"{objeto.imagen.stem}_{objeto.indice:03d}.jpg"
        ruta_relativa = Path("crops") / particion / objeto.clase / nombre
        ruta_salida = salida / ruta_relativa
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(ruta_salida), letterbox(recorte, TAMANO),
                           [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"No se pudo escribir el recorte: {ruta_salida}")

        manifiesto.append({
            "recorte": ruta_relativa.as_posix(),
            "clase": objeto.clase,
            "video": objeto.video,
            "imagen": objeto.imagen.name,
            "objeto": str(objeto.indice),
            "particion": particion,
        })
        totales[(particion, objeto.clase)] += 1

    salida.mkdir(parents=True, exist_ok=True)
    guardar_csv(salida / "manifiesto.csv", manifiesto)
    with (salida / "excluidos.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=["anotacion", "motivo"])
        escritor.writeheader()
        escritor.writerows(excluidos)

    print(f"Recortes generados: {len(manifiesto)} ({salida})")
    particiones_presentes = ("train", "validacion")
    if "prueba" in particiones.values():
        particiones_presentes += ("prueba",)
    for particion in particiones_presentes:
        print(f"  {particion}: " + ", ".join(f"{clase}={totales[(particion, clase)]}" for clase in CLASES))
    print("Vídeos por partición:")
    for video, particion in sorted(particiones.items()):
        print(f"  {particion}: {video}")
    print(f"Anotaciones excluidas: {len(excluidos)} (detalles en {salida / 'excluidos.csv'})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fotogramas", type=Path, default=Path("data/frames_etiquetar"))
    parser.add_argument("--anotaciones", type=Path, default=Path("data/etiquetas_sam"))
    parser.add_argument("--eventos", type=Path, default=Path("data/eventos_video.csv"))
    parser.add_argument("--salida", type=Path, default=Path("data/dataset_sam"))
    parser.add_argument(
        "--videos-prueba",
        nargs="+",
        help=(
            "Nombres exactos de los vídeos que se reservarán para prueba. "
            "Elija vídeos que no hayan influido en el entrenamiento ni en el ajuste."
        ),
    )
    args = parser.parse_args()
    preparar(
        args.fotogramas,
        args.anotaciones,
        args.eventos,
        args.salida,
        set(args.videos_prueba) if args.videos_prueba else None,
    )


if __name__ == "__main__":
    main()
