"""Localizador clásico de azulejos (umbral + morfología). Prototipo para fotogramas de la cinta.

Uso (desde la raíz):
    python -m entrenamiento.dataset.localizador [carpeta_entrada] [carpeta_salida]
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

AREA_MIN = 0.012
AREA_MAX = 0.45
SOLIDEZ_MIN = 0.80


def localizar(img: np.ndarray, erosion: int = 4) -> list[np.ndarray]:
    """Devuelve el casco convexo (Nx1x2) de cada candidato a azulejo."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    _, claro = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = cv2.bitwise_and(claro, (s < 110).astype(np.uint8) * 255)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # Erosionar separa azulejos pegados por huecos finos; se deshace tras etiquetar.
    nucleo_er = nucleo
    erosionada = cv2.erode(mascara, nucleo_er, iterations=erosion)
    n, etiquetas = cv2.connectedComponents(erosionada)
    area_img = img.shape[0] * img.shape[1]
    cascos = []
    for i in range(1, n):
        comp = (etiquetas == i).astype(np.uint8) * 255
        if cv2.countNonZero(comp) < AREA_MIN * area_img:
            continue
        comp = cv2.dilate(comp, nucleo_er, iterations=erosion)
        contornos, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(contornos, key=cv2.contourArea)
        casco = cv2.convexHull(c)
        area = cv2.contourArea(casco)
        if not AREA_MIN * area_img <= area <= AREA_MAX * area_img:
            continue
        if cv2.contourArea(c) / area < SOLIDEZ_MIN:
            continue
        cascos.append(casco)
    return cascos


def dibujar(img: np.ndarray, cascos: list[np.ndarray]) -> np.ndarray:
    salida = img.copy()
    for k, c in enumerate(cascos):
        cv2.polylines(salida, [c], True, (0, 255, 0), 3)
        x, y = c[:, 0, :].mean(axis=0).astype(int)
        cv2.putText(salida, str(k), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return salida


def main() -> None:
    entrada = Path(sys.argv[1] if len(sys.argv) > 1 else "data/video_frames")
    salida = Path(sys.argv[2] if len(sys.argv) > 2 else "data/localizador_prueba")
    salida.mkdir(parents=True, exist_ok=True)
    resumen = []
    for ruta in sorted(entrada.glob("*.jpg")):
        if ruta.name.startswith("hoja_"):
            continue
        img = cv2.imread(str(ruta))
        cascos = localizar(img)
        cv2.imwrite(str(salida / ruta.name), dibujar(img, cascos))
        resumen.append(f"{ruta.name}: {len(cascos)} azulejos")
    (salida / "resumen.txt").write_text("\n".join(resumen), encoding="utf-8")


if __name__ == "__main__":
    main()
