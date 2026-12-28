"""Extrae fotogramas de los vídeos para etiquetarlos con SAM (data/frames_etiquetar).

Los vídeos de origen no se modifican. Uso (desde la raíz):
    python -m entrenamiento.dataset.muestreo_frames
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2

from entrenamiento.dataset.frames_video import localizar, segundos

PASO_S = 2.0
# (inicio, fin) en segundos; None = vídeo completo. Solo .mp4 (sin cajas de IA grabadas).
VENTANAS: dict[str, tuple[float, float] | None] = {
    "VID_20200604_045604.mp4": (130.0, 190.0),
    "VID_20200604_020543.mp4": None,
    "VID_20200604_020657.mp4": None,
    "VID_20200604_020755.mp4": None,
}


def nombre(video: str, t: float) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "_", Path(video).stem).strip("_")
    return f"{base}_t{t:07.2f}s.jpg"


def guardar(cap: cv2.VideoCapture, video: str, t: float, destino: Path) -> bool:
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, round(t * fps)))
    ok, img = cap.read()
    if ok:
        cv2.imwrite(str(destino / nombre(video, t)), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return ok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, default=Path("entrenamiento/datos_originales/AZULEJOS/VIDEOS"))
    p.add_argument("--eventos", type=Path, default=Path("data/eventos_video.csv"))
    p.add_argument("--salida", type=Path, default=Path("data/frames_etiquetar"))
    args = p.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    informe = []
    for video, ventana in VENTANAS.items():
        ruta = localizar(args.videos, video)
        if ruta is None:
            informe.append(f"{video}: NO ENCONTRADO")
            continue
        cap = cv2.VideoCapture(str(ruta))
        duracion = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        inicio, fin = ventana or (0.0, duracion)
        t, n = inicio, 0
        while t < min(fin, duracion):
            n += guardar(cap, video, t, args.salida)
            t += PASO_S
        cap.release()
        informe.append(f"{video}: {n} fotogramas ({inicio:.0f}s-{min(fin, duracion):.0f}s)")

    # Fotogramas marcados como limpios en eventos_video.csv (incluye .avi sin cajas de IA).
    limpios = 0
    for e in csv.DictReader(args.eventos.open(encoding="utf-8")):
        if e["limpio"] != "si":
            continue
        ruta = localizar(args.videos, e["video"])
        if ruta is None:
            continue
        cap = cv2.VideoCapture(str(ruta))
        limpios += guardar(cap, e["video"], segundos(e["tiempo"]), args.salida)
        cap.release()
    informe.append(f"Fotogramas limpios de eventos: {limpios}")

    (args.salida / "informe.txt").write_text("\n".join(informe), encoding="utf-8")


if __name__ == "__main__":
    main()
