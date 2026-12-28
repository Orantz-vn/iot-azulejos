"""Confirmación en memoria de episodios; no identifica piezas ni envía alertas."""

import logging
import math
from dataclasses import dataclass
from uuid import uuid4

from raspberry.src.detector import DetectorError, Prediction


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeConfiguration:
    """Parámetros de ensayo pendientes de calibración con datos representativos."""

    defect_predictions: int = 3
    good_predictions: int = 3
    minimum_confidence: float = 0.8

    def __post_init__(self) -> None:
        for value in (self.defect_predictions, self.good_predictions):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DetectorError("Las rachas de confirmación y rearme deben ser enteros positivos.")
        if (
            isinstance(self.minimum_confidence, bool)
            or not isinstance(self.minimum_confidence, (int, float))
            or not 0 <= self.minimum_confidence <= 1
            or not math.isfinite(self.minimum_confidence)
        ):
            raise DetectorError("La confianza mínima debe ser un número finito entre 0 y 1.")


@dataclass(frozen=True)
class DefectEvent:
    """Evento de episodio con la predicción que completó su confirmación."""

    event_id: str
    prediction: Prediction


class EpisodeManager:
    """Consume predicciones ordenadas de una sola fuente y una sola ROI."""

    def __init__(self, configuration: EpisodeConfiguration | None = None) -> None:
        self._configuration = configuration if configuration is not None else EpisodeConfiguration()
        self._defect_streak = 0
        self._good_streak = 0
        self._episode_active = False

    @property
    def episode_active(self) -> bool:
        """Indica un episodio confirmado, no el estado de cámara ni de Telegram."""
        return self._episode_active

    def update(self, prediction: Prediction) -> DefectEvent | None:
        """Emite una sola vez por episodio; None no significa pieza buena."""
        if not isinstance(prediction, Prediction):
            self._interrupt_streaks()
            raise DetectorError("El gestor de episodios requiere una predicción válida.")
        if prediction.confidence < self._configuration.minimum_confidence:
            self._interrupt_streaks()
            return None

        if prediction.label == "defectuoso":
            self._good_streak = 0
            if not self._episode_active:
                self._defect_streak += 1
                if self._defect_streak >= self._configuration.defect_predictions:
                    self._episode_active = True
                    self._interrupt_streaks()
                    return DefectEvent(str(uuid4()), prediction)
        else:
            self._defect_streak = 0
            if self._episode_active:
                self._good_streak += 1
                if self._good_streak >= self._configuration.good_predictions:
                    self._episode_active = False
                    self._interrupt_streaks()
        return None

    def interrupt_streaks(self) -> None:
        """Corta rachas discontinuas (p. ej. pausa) sin rearmar ni indicar error."""
        self._interrupt_streaks()

    def report_error(self) -> None:
        """Interrumpe las rachas sin rearmar; el llamador debe señalar también la causa."""
        self._interrupt_streaks()
        _LOGGER.error(
            "Inspección fallida: rachas interrumpidas; episodio activo=%s. "
            "No se interpreta como pieza buena.",
            self._episode_active,
        )

    def _interrupt_streaks(self) -> None:
        self._defect_streak = 0
        self._good_streak = 0
