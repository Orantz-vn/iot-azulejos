"""Máscara exacta por objeto en RLE por filas; polígonos antiguos compatibles."""

from __future__ import annotations

import cv2
import numpy as np


def codificar(mascara: np.ndarray) -> dict:
    plana = np.asarray(mascara, dtype=bool).ravel()
    cambios = np.flatnonzero(plana[1:] != plana[:-1]) + 1
    cuentas = np.diff(np.r_[0, cambios, plana.size]).tolist()
    if plana.size and plana[0]:
        cuentas.insert(0, 0)
    return {"formato": "rle_c", "tamano": list(mascara.shape), "cuentas": cuentas}


def decodificar(datos: dict, forma: tuple[int, int]) -> np.ndarray:
    if datos.get("formato") != "rle_c" or datos.get("tamano") != list(forma):
        raise ValueError("Formato o dimensiones de máscara incompatibles")
    cuentas = datos["cuentas"]
    if (not cuentas or any(type(n) is not int or n < 0 for n in cuentas)
            or sum(cuentas) != forma[0] * forma[1]):
        raise ValueError("RLE no válido")
    return np.repeat(np.arange(len(cuentas)) % 2, cuentas).reshape(forma).astype(bool)


def mascara_objeto(objeto: dict, forma: tuple[int, int]) -> np.ndarray:
    if "mascara" in objeto:
        return decodificar(objeto["mascara"], forma)
    # Las anotaciones antiguas no contienen la máscara original recuperable.
    mascara = np.zeros(forma, np.uint8)
    if "poligono" not in objeto:
        x1, y1, x2, y2 = (objeto[k] for k in ("xmin", "ymin", "xmax", "ymax"))
        if (any(type(n) is not int for n in (x1, y1, x2, y2))
                or not (0 <= x1 < x2 <= forma[1] and 0 <= y1 < y2 <= forma[0])):
            raise ValueError("Caja fuera de límites")
        mascara[y1:y2, x1:x2] = 1
        return mascara.astype(bool)
    cv2.fillPoly(mascara, [np.asarray(objeto["poligono"], np.int32)], 1)
    return mascara.astype(bool)


def crear_objeto(mascara: np.ndarray, clase: str) -> dict:
    mascara = np.asarray(mascara, dtype=bool)
    if mascara.ndim != 2 or not mascara.any():
        raise ValueError("La máscara está vacía o no es bidimensional")
    if clase not in ("bueno", "defectuoso"):
        raise ValueError("Clase no válida")
    contornos, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Campo legado: contorno externo mayor, no representa huecos/islas.
    poligono = max(contornos, key=cv2.contourArea)[:, 0, :]
    ys, xs = np.nonzero(mascara)
    return {
        "clase": clase,
        "xmin": int(xs.min()), "ymin": int(ys.min()),
        "xmax": int(xs.max() + 1), "ymax": int(ys.max() + 1),
        "poligono": poligono.tolist(),
        "mascara": codificar(mascara),
    }
