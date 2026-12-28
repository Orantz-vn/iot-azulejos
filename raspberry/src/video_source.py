"""Lectura local de fotogramas de cámara o archivo de vídeo."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Protocol

import cv2

from raspberry.src.detector import CameraCapture, DetectorError, ImageFrame


class VideoCapture(CameraCapture, Protocol):
    def get(self, prop_id: int) -> float:
        """Lee metadatos de reproducción."""


class FrameSource:
    """Gestiona una fuente local y distingue fin de archivo de fallo de cámara."""

    def __init__(
        self,
        source: int | Path,
        *,
        capture_factory: Callable[[int | str], VideoCapture] | None = None,
        camera_factory: Callable[[int], CameraCapture] | None = None,
    ) -> None:
        if isinstance(source, bool) or not isinstance(source, (int, Path)):
            raise DetectorError("La fuente debe ser un índice de cámara o un archivo local.")
        if isinstance(source, int) and source < 0:
            raise DetectorError("El índice de cámara no puede ser negativo.")
        if isinstance(source, Path) and not source.is_file():
            raise DetectorError("No existe el archivo de vídeo local.")
        self.source = source
        self._factory = capture_factory or cv2.VideoCapture
        self._camera_factory = camera_factory
        self._capture: CameraCapture | None = None
        self._frames_read = 0
        self._frame_count = 0
        self.fps: float | None = None

    def __enter__(self) -> FrameSource:
        video: VideoCapture | None = None
        if isinstance(self.source, Path):
            video = self._factory(str(self.source))
            capture = video
        else:
            capture = (
                self._camera_factory(self.source)
                if self._camera_factory is not None
                else self._factory(self.source)
            )
        try:
            if not capture.isOpened():
                raise DetectorError("No se pudo abrir la cámara o el vídeo local.")
            if video is not None:
                count = video.get(cv2.CAP_PROP_FRAME_COUNT)
                fps = video.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(count) or count < 1:
                    raise DetectorError("El vídeo no proporciona un número de fotogramas válido.")
                if not math.isfinite(fps) or fps <= 0:
                    raise DetectorError("El vídeo no proporciona FPS válidos.")
                self._frame_count = int(count)
                self.fps = fps
        except BaseException:
            capture.release()
            raise
        self._capture = capture
        self._frames_read = 0
        return self

    def read(self) -> ImageFrame | None:
        """Devuelve None solo al completar el número de fotogramas del archivo."""
        if self._capture is None:
            raise DetectorError("La fuente no está abierta.")
        if isinstance(self.source, Path) and self._frames_read >= self._frame_count:
            return None
        success, frame = self._capture.read()
        if not success or frame is None:
            raise DetectorError(
                "No se pudo leer un fotograma; la inspección está interrumpida."
            )
        self._frames_read += 1
        return frame

    def __exit__(self, *_args: object) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
