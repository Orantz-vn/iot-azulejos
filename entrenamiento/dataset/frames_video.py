"""Extrae fotogramas de data/eventos_video.csv para revisarlos y etiquetarlos.

Los vídeos de origen no se modifican. Uso (desde la raíz):
    python -m entrenamiento.dataset.frames_video
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def segundos(texto: str) -> float:
    minutos, seg = texto.split(":")
    return int(minutos) * 60 + float(seg)


def localizar(raiz: Path, nombre: str) -> Path | None:
    return next(raiz.rglob(nombre), None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, default=Path("entrenamiento/datos_originales/AZULEJOS/VIDEOS"))
    p.add_argument("--eventos", type=Path, default=Path("data/eventos_video.csv"))
    p.add_argument("--salida", type=Path, default=Path("data/video_frames"))
    args = p.parse_args()

    eventos = list(csv.DictReader(args.eventos.open(encoding="utf-8")))
    por_video = defaultdict(list)
    for e in eventos:
        por_video[e["video"]].append(e)

    args.salida.mkdir(parents=True, exist_ok=True)
    informe = []
    for nombre, lista in por_video.items():
        ruta = localizar(args.videos, nombre)
        if ruta is None:
            informe.append(f"{nombre}: NO ENCONTRADO")
            continue
        cap = cv2.VideoCapture(str(ruta))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        informe.append(f"{nombre}: {ancho}x{alto} {fps:.1f}fps {total / fps:.0f}s")
        miniaturas = []
        for e in lista:
            t = segundos(e["tiempo"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, round(t * fps)))
            ok, img = cap.read()
            if not ok:
                informe.append(f"  {e['tiempo']}: no se pudo leer (fuera de rango)")
                continue
            base = re.sub(r"[^A-Za-z0-9]+", "_", Path(nombre).stem).strip("_")
            archivo = args.salida / f"{base}_{e['tiempo'].replace(':', 'm')}_{e['evento']}_{'limpio' if e['limpio'] == 'si' else 'cajas'}.jpg"
            cv2.imwrite(str(archivo), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            mini = cv2.resize(img, (480, round(alto * 480 / ancho)))
            cv2.putText(mini, f"{e['tiempo']} {e['evento']}", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            miniaturas.append(mini)
        cap.release()
        if miniaturas:
            alto_m = max(m.shape[0] for m in miniaturas)
            miniaturas = [cv2.copyMakeBorder(m, 0, alto_m - m.shape[0], 0, 0, cv2.BORDER_CONSTANT) for m in miniaturas]
            while len(miniaturas) % 3:
                miniaturas.append(np.zeros_like(miniaturas[0]))
            filas = [np.hstack(miniaturas[i:i + 3]) for i in range(0, len(miniaturas), 3)]
            cv2.imwrite(str(args.salida / f"hoja_{re.sub(r'[^A-Za-z0-9]+', '_', Path(nombre).stem).strip('_')}.jpg"),
                        np.vstack(filas))

    (args.salida / "informe.txt").write_text("\n".join(informe), encoding="utf-8")


if __name__ == "__main__":
    main()
