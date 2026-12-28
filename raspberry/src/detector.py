"""Prototipo local de inspección de una región configurable de la cámara."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

import numpy as np
from numpy.typing import NDArray


ImageFrame = NDArray[np.uint8]
TileLabel = Literal["bueno", "defectuoso"]


class DetectorError(RuntimeError):
    """Error de configuración, captura o salida del detector."""


@dataclass(frozen=True)
class RegionOfInterest:
    """Rectángulo de inspección expresado en píxeles desde la esquina superior izquierda."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise DetectorError("Las coordenadas y dimensiones de la ROI deben ser enteras.")
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise DetectorError(
                "La ROI requiere coordenadas no negativas y dimensiones positivas."
            )


@dataclass(frozen=True)
class Prediction:
    """Clasificación de un recorte; no implica que el recorte sea un azulejo localizado."""

    label: TileLabel
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or self.label not in {"bueno", "defectuoso"}:
            raise DetectorError("La etiqueta debe ser 'bueno' o 'defectuoso'.")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0 <= self.confidence <= 1
            or not math.isfinite(self.confidence)
        ):
            raise DetectorError("La confianza debe ser un número finito entre 0 y 1.")


class Predictor(Protocol):
    """Interfaz para el predictor que se integrará con un modelo validado."""

    def predict(self, image: ImageFrame) -> Prediction:
        """Clasifica el recorte BGR de la ROI."""


class CameraCapture(Protocol):
    def isOpened(self) -> bool:
        """Indica si se pudo abrir la cámara."""

    def read(self) -> tuple[bool, ImageFrame | None]:
        """Lee un fotograma."""

    def release(self) -> None:
        """Libera el recurso de cámara."""


@dataclass(frozen=True)
class InspectionResult:
    roi: RegionOfInterest
    prediction: Prediction


class TileDetector:
    """Extrae una ROI y delega la clasificación sin asumir un modelo concreto."""

    def __init__(self, roi: RegionOfInterest, predictor: Predictor) -> None:
        self._roi = roi
        self._predictor = predictor

    def inspect(self, frame: ImageFrame) -> InspectionResult:
        """Clasifica una ROI de un fotograma BGR; propaga los fallos de inferencia."""
        if not isinstance(frame, np.ndarray):
            raise DetectorError("El fotograma debe ser un array NumPy.")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise DetectorError("El fotograma debe ser una imagen BGR no vacía de tres canales.")
        if frame.dtype != np.uint8:
            raise DetectorError("El fotograma debe usar valores uint8.")

        frame_height, frame_width = frame.shape[:2]
        if (
            self._roi.x + self._roi.width > frame_width
            or self._roi.y + self._roi.height > frame_height
        ):
            raise DetectorError("La ROI queda fuera de los límites del fotograma.")

        crop = frame[
            self._roi.y : self._roi.y + self._roi.height,
            self._roi.x : self._roi.x + self._roi.width,
        ].copy()
        prediction = self._predictor.predict(crop)
        if not isinstance(prediction, Prediction):
            raise DetectorError("El predictor devolvió un resultado no válido.")
        return InspectionResult(self._roi, prediction)


def run_camera(
    detector: TileDetector,
    camera_index: int,
    stop_event: threading.Event,
    on_result: Callable[[InspectionResult], None],
    *,
    camera_factory: Callable[[int], CameraCapture] | None = None,
) -> None:
    """Inspecciona fotogramas hasta solicitar parada y libera siempre la cámara."""
    from raspberry.src.video_source import FrameSource

    if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
        raise DetectorError("El índice de cámara debe ser un entero no negativo.")

    with FrameSource(camera_index, camera_factory=camera_factory) as camera:
        while not stop_event.is_set():
            frame = camera.read()
            if frame is None:
                raise DetectorError("La cámara no pudo leer un fotograma.")
            on_result(detector.inspect(frame))
