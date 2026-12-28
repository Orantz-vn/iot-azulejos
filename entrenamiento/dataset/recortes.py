"""Genera recortes de azulejos (letterbox) y hojas de muestra a partir de data/inventario.csv.

Los originales de entrenamiento/datos_originales/AZULEJOS no se modifican. Uso (desde la raíz):
    python -m entrenamiento.dataset.recortes
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

TAMANO = 224
MARGEN = 0.05
LADO_MINIMO = 32
RELLENO = (114, 114, 114)
# Las cajas del XML están en coordenadas sin rotar por EXIF.
LECTURA = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION


def letterbox(img: np.ndarray, lado: int = TAMANO) -> np.ndarray:
    alto, ancho = img.shape[:2]
    escala = lado / max(alto, ancho)
    nuevo = cv2.resize(img, (max(1, round(ancho * escala)), max(1, round(alto * escala))),
                       interpolation=cv2.INTER_AREA)
    lienzo = np.full((lado, lado, 3), RELLENO, dtype=np.uint8)
    y0 = (lado - nuevo.shape[0]) // 2
    x0 = (lado - nuevo.shape[1]) // 2
    lienzo[y0:y0 + nuevo.shape[0], x0:x0 + nuevo.shape[1]] = nuevo
    return lienzo


def recortar(img: np.ndarray, xmin: int, ymin: int, xmax: int, ymax: int) -> np.ndarray | None:
    alto, ancho = img.shape[:2]
    mx = round((xmax - xmin) * MARGEN)
    my = round((ymax - ymin) * MARGEN)
    x0, y0 = max(0, xmin - mx), max(0, ymin - my)
    x1, y1 = min(ancho, xmax + mx), min(alto, ymax + my)
    if x1 - x0 < LADO_MINIMO or y1 - y0 < LADO_MINIMO:
        return None
    return img[y0:y1, x0:x1]


def hoja(rutas: list[Path], destino: Path, columnas: int = 8, miniatura: int = 112) -> None:
    celdas = [cv2.resize(cv2.imread(str(r)), (miniatura, miniatura)) for r in rutas]
    while len(celdas) % columnas:
        celdas.append(np.full((miniatura, miniatura, 3), 40, dtype=np.uint8))
    filas = [np.hstack(celdas[i:i + columnas]) for i in range(0, len(celdas), columnas)]
    cv2.imwrite(str(destino), np.vstack(filas))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--origen", type=Path, default=Path("entrenamiento/datos_originales/AZULEJOS"))
    p.add_argument("--inventario", type=Path, default=Path("data/inventario.csv"))
    p.add_argument("--salida", type=Path, default=Path("data"))
    p.add_argument("--muestra", type=int, default=48)
    args = p.parse_args()

    informe: list[str] = []

    # crops/ es salida de este script: se regenera entera para no dejar clases obsoletas.
    shutil.rmtree(args.salida / "crops", ignore_errors=True)

    def log(texto: str) -> None:
        informe.append(texto)
        print(texto)

    filas = list(csv.DictReader(args.inventario.open(encoding="utf-8")))
    por_foto: dict[str, list[dict]] = defaultdict(list)
    for f in filas:
        por_foto[f["foto"]].append(f)

    manifiesto = []
    descartados = []
    tamano_distinto = []
    for foto, objetos in por_foto.items():
        img = cv2.imread(str(args.origen / foto), LECTURA)
        if img is None:
            descartados.append((foto, "no se pudo leer"))
            continue
        if img.shape[1] < max(int(o["xmax"]) for o in objetos) or img.shape[0] < max(int(o["ymax"]) for o in objetos):
            tamano_distinto.append(foto)
        carpeta_slug = re.sub(r"[^A-Za-z0-9]+", "_", str(Path(foto).parent)).strip("_")
        for k, o in enumerate(objetos):
            recorte = recortar(img, int(o["xmin"]), int(o["ymin"]), int(o["xmax"]), int(o["ymax"]))
            if recorte is None:
                descartados.append((foto, f"caja demasiado pequeña ({o['etiqueta_original']})"))
                continue
            ruta = args.salida / "crops" / o["clase"] / f"{carpeta_slug}_{Path(foto).stem}_{k}.jpg"
            ruta.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ruta), letterbox(recorte), [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifiesto.append({
                "recorte": str(ruta.relative_to(args.salida)),
                "foto": foto,
                "carpeta": o["carpeta"],
                "etiqueta_original": o["etiqueta_original"],
                "clase": o["clase"],
            })

    with (args.salida / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifiesto[0].keys()))
        w.writeheader()
        w.writerows(manifiesto)

    log(f"Recortes generados: {len(manifiesto)}")
    for (clase, etiq), n in sorted(Counter((m["clase"], m["etiqueta_original"]) for m in manifiesto).items()):
        log(f"  {clase:<11} {etiq:<14} {n}")
    log(f"Descartados: {len(descartados)}")
    for d in descartados[:10]:
        log(f"  {d}")
    log(f"Fotos cuyas cajas no caben en la imagen sin rotar: {len(tamano_distinto)}")
    for d in tamano_distinto[:10]:
        log(f"  {d}")

    rng = random.Random(0)
    (args.salida / "hojas").mkdir(exist_ok=True)
    por_etiqueta = defaultdict(list)
    for m in manifiesto:
        por_etiqueta[m["etiqueta_original"]].append(args.salida / m["recorte"])
    for etiq, rutas in por_etiqueta.items():
        hoja(rng.sample(rutas, min(args.muestra, len(rutas))), args.salida / "hojas" / f"{etiq}.jpg")
    log(f"Hojas de muestra en {args.salida / 'hojas'}")

    (args.salida / "informe_recortes.txt").write_text("\n".join(informe), encoding="utf-8")


if __name__ == "__main__":
    main()
