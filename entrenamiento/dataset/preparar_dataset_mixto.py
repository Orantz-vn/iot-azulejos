"""Unifica fotos y fotogramas aceptados, conservando procedencia y anotaciones."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2

from entrenamiento.dataset.originales_sam import cargar_manifiesto
from entrenamiento.dataset.preparar_dataset_sam import (
    CLASES, ObjetoEtiquetado, cargar_origenes, dividir_por_video, leer_objetos,
)
from entrenamiento.dataset.recortes import LECTURA, TAMANO, letterbox, recortar
from entrenamiento.dataset.anotaciones import rechazar_clasificacion


def preparar(
    manifiesto_originales: Path,
    etiquetas_fotos: Path,
    etiquetas_video: Path,
    fotogramas: Path,
    eventos: Path,
    salida: Path,
) -> None:
    rechazar_clasificacion(etiquetas_fotos)
    rechazar_clasificacion(etiquetas_video)
    if salida.exists():
        raise FileExistsError(f"La salida ya existe; use una carpeta nueva: {salida}")
    objetos, excluidos = leer_objetos(
        etiquetas_video, fotogramas, cargar_origenes(eventos), solo_aceptadas=True
    )
    fuentes: dict[Path, tuple[str, Path, str]] = {
        objeto.imagen: ("video", etiquetas_video / f"{objeto.imagen.stem}.json",
                        objeto.imagen.name)
        for objeto in objetos
    }
    for entrada in cargar_manifiesto(manifiesto_originales):
        etiqueta = etiquetas_fotos / f"{entrada.identificador}.json"
        if not etiqueta.is_file():
            excluidos.append({"anotacion": etiqueta.name, "motivo": "sin etiqueta humana"})
            continue
        datos = json.loads(etiqueta.read_text(encoding="utf-8"))
        if datos.get("estado") != "aceptada":
            excluidos.append({"anotacion": etiqueta.name,
                              "motivo": f"estado no aceptado: {datos.get('estado', 'sin_estado')}"})
            continue
        if not datos.get("objetos"):
            excluidos.append({"anotacion": etiqueta.name, "motivo": "aceptada sin objetos"})
            continue
        if datos.get("origen") != entrada.fuente or datos.get("imagen") != entrada.ruta.name:
            raise ValueError(f"Etiqueta de otro original: {etiqueta}")
        imagen = cv2.imread(str(entrada.ruta), LECTURA)
        if imagen is None:
            raise OSError(f"Original ilegible: {entrada.ruta}")
        alto, ancho = imagen.shape[:2]
        if (datos.get("alto"), datos.get("ancho")) != (alto, ancho):
            raise ValueError(f"Dimensiones incompatibles: {etiqueta}")
        # La carpeta original completa es un grupo conservador, no una foto aislada.
        grupo = "fotos:" + Path(entrada.fuente).parts[0]
        for indice, objeto in enumerate(datos["objetos"]):
            if objeto.get("revision") == "pendiente" or objeto.get("clase") not in CLASES:
                raise ValueError(f"Objeto no aceptado o clase incorrecta: {etiqueta} #{indice}")
            caja = tuple(int(objeto[campo]) for campo in ("xmin", "ymin", "xmax", "ymax"))
            xmin, ymin, xmax, ymax = caja
            if not (0 <= xmin < xmax <= ancho and 0 <= ymin < ymax <= alto):
                raise ValueError(f"Caja fuera de límites: {etiqueta} #{indice}")
            objetos.append(ObjetoEtiquetado(
                entrada.ruta, grupo, indice, objeto["clase"], (xmin, ymin, xmax, ymax)
            ))
        fuentes[entrada.ruta] = ("foto", etiqueta, entrada.fuente)
    if {tipo for tipo, _, _ in fuentes.values()} != {"foto", "video"}:
        raise ValueError("Se necesitan fotos y fotogramas aceptados para el dataset mixto.")

    padres = {objeto.video: objeto.video for objeto in objetos}

    def raiz(grupo: str) -> str:
        while padres[grupo] != grupo:
            grupo = padres[grupo]
        return grupo

    hashes: dict[str, str] = {}
    duplicados = 0
    for ruta in sorted(fuentes):
        digest = hashlib.sha256()
        with ruta.open("rb") as archivo:
            for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
                digest.update(bloque)
        valor = digest.hexdigest()
        grupo = next(objeto.video for objeto in objetos if objeto.imagen == ruta)
        if valor in hashes:
            padres[raiz(grupo)] = raiz(hashes[valor])
            duplicados += 1
        else:
            hashes[valor] = grupo
    objetos = [replace(objeto, video=raiz(objeto.video)) for objeto in objetos]
    particiones = dividir_por_video(objetos)
    salida.mkdir(parents=True)
    anotaciones = salida / "anotaciones"
    anotaciones.mkdir()
    filas = []
    for objeto in objetos:
        tipo, etiqueta, origen = fuentes[objeto.imagen]
        identificador = ("foto_" if tipo == "foto" else "video_") + etiqueta.stem
        imagen = cv2.imread(str(objeto.imagen), LECTURA if tipo == "foto" else cv2.IMREAD_COLOR)
        if imagen is None:
            raise OSError(f"Imagen ilegible: {objeto.imagen}")
        recorte = recortar(imagen, *objeto.caja)
        if recorte is None:
            raise ValueError(f"Recorte demasiado pequeño: {etiqueta} #{objeto.indice}")
        particion = particiones[objeto.video]
        relativa = Path("crops") / particion / objeto.clase / f"{identificador}_{objeto.indice:03d}.jpg"
        destino = salida / relativa
        destino.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destino), letterbox(recorte, TAMANO),
                           [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"No se pudo escribir: {destino}")
        copia = anotaciones / f"{identificador}.json"
        if not copia.exists():
            copia.write_bytes(etiqueta.read_bytes())
        filas.append({
            "recorte": relativa.as_posix(), "clase": objeto.clase, "video": objeto.video,
            "imagen": f"{identificador}.jpg", "objeto": str(objeto.indice),
            "particion": particion, "tipo_origen": tipo, "origen": origen,
            "etiqueta_original": str(etiqueta.resolve()),
        })
    for nombre, registros, columnas in (
        ("manifiesto.csv", filas, list(filas[0])),
        ("excluidos.csv", excluidos, ["anotacion", "motivo"]),
    ):
        with (salida / nombre).open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=columnas)
            escritor.writeheader()
            escritor.writerows(registros)
    resumen = {
        "recortes": len(filas), "imagenes_fuente": len(fuentes),
        "duplicados_exactos_agrupados": duplicados,
        "conteos": dict(Counter(
            f"{fila['particion']}/{fila['tipo_origen']}/{fila['clase']}" for fila in filas
        )),
        "grupos": particiones,
        "limitacion": (
            "Validación exploratoria; no hay prueba independiente. Se agrupan vídeos "
            "y carpetas de fotos completas. SHA-256 identifica duplicados de archivo, "
            "no imágenes casi idénticas ni sesiones comunes entre fuentes."
        ),
    }
    (salida / "resumen.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifiesto-originales", type=Path,
                        default=Path("data/originales_sam/manifiesto.json"))
    parser.add_argument("--etiquetas-fotos", type=Path, default=Path("data/etiquetas_originales_sam"))
    parser.add_argument("--etiquetas-video", type=Path, default=Path("data/etiquetas_sam"))
    parser.add_argument("--fotogramas", type=Path, default=Path("data/frames_etiquetar"))
    parser.add_argument("--eventos", type=Path, default=Path("data/eventos_video.csv"))
    parser.add_argument("--salida", type=Path, default=Path("data/dataset_entrenamiento"))
    args = parser.parse_args()
    preparar(args.manifiesto_originales, args.etiquetas_fotos, args.etiquetas_video,
             args.fotogramas, args.eventos, args.salida)


if __name__ == "__main__":
    main()
