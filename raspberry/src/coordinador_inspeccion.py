"""Coordinación local de captura, inferencia y episodios, sin Telegram."""

import logging
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from raspberry.src.detector import DetectorError, ImageFrame, InspectionResult, TileDetector
from raspberry.src.eventos_defecto import DefectEvent, EpisodeManager
from raspberry.src.video_source import FrameSource


_LOGGER = logging.getLogger(__name__)


class InspectionState(str, Enum):
    NO_MODEL = "sin_modelo"
    INSPECTING = "inspeccionando"
    EPISODE_CONFIRMED = "episodio_confirmado"
    ERROR = "error"
    STOPPED = "detenido"


@dataclass(frozen=True)
class CoordinatedResult:
    inspection: InspectionResult
    event: DefectEvent | None
    state: InspectionState


class InspectionCoordinator:
    """Una instancia por sesión, fuente y ROI; consumo secuencial, no concurrente."""

    def __init__(
        self,
        detector: TileDetector | None,
        episodes: EpisodeManager | None = None,
    ) -> None:
        self._detector = detector
        self._episodes = episodes if episodes is not None else EpisodeManager()
        self._state = InspectionState.NO_MODEL if detector is None else InspectionState.STOPPED
        self._has_run = False

    @property
    def state(self) -> InspectionState:
        return self._state

    def _set_state(self, state: InspectionState) -> None:
        if self._state != state:
            self._state = state
            _LOGGER.info("Estado de inspección: %s", state.value)

    def _require_detector(self) -> TileDetector:
        if self._detector is None:
            _LOGGER.warning("Modelo no disponible: sin detección.")
            raise DetectorError("Modelo no disponible: sin detección.")
        if self._state == InspectionState.ERROR:
            raise DetectorError("Sesión en error; cree un nuevo coordinador para reiniciar.")
        return self._detector

    def _fail(self, stage: str) -> None:
        self._episodes.report_error()
        self._set_state(InspectionState.ERROR)
        _LOGGER.error("Inspección detenida; categoría=%s.", stage)

    def process(self, frame: ImageFrame) -> CoordinatedResult:
        """Procesa un fotograma; la ausencia de evento no implica pieza buena."""
        detector = self._require_detector()
        try:
            inspection = detector.inspect(frame)
            event = self._episodes.update(inspection.prediction)
        except Exception:
            # El predictor es sustituible: no exponer excepciones que contengan datos privados.
            self._fail("inferencia")
            raise DetectorError(
                "Fallo de inferencia/procesamiento; sesión de inspección detenida."
            ) from None
        self._set_state(
            InspectionState.EPISODE_CONFIRMED
            if self._episodes.episode_active else InspectionState.INSPECTING
        )
        if event is not None:
            _LOGGER.info("Evento local de defecto confirmado; event_id=%s.", event.event_id)
        return CoordinatedResult(inspection, event, self._state)

    def run(
        self,
        source: FrameSource,
        stop_event: threading.Event,
        on_result: Callable[[CoordinatedResult], None] | None = None,
    ) -> None:
        """Ejecuta una sesión hasta fin/parada o error; no reintenta ni envía alertas."""
        self._require_detector()
        if self._has_run:
            raise DetectorError("Use un nuevo coordinador para una nueva sesión de captura.")
        self._has_run = True
        stage = "apertura"
        try:
            with source as frames:
                while not stop_event.is_set():
                    stage = "captura"
                    frame = frames.read()
                    if frame is None:
                        break
                    stage = "inferencia"
                    result = self.process(frame)
                    if on_result is not None:
                        stage = "consumidor_resultados"
                        on_result(result)
                stage = "cierre"
        except Exception:
            if self._state != InspectionState.ERROR:
                self._fail(stage)
            raise DetectorError(
                f"Fallo de inspección ({stage}); sesión detenida."
            ) from None
        except BaseException:
            self._set_state(InspectionState.STOPPED)
            raise
        self._set_state(InspectionState.STOPPED)
