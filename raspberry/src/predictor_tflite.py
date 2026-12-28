"""Predictor LiteRT para el contrato DEMO de clasificación de azulejos."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from raspberry.src.detector import DetectorError, ImageFrame, Prediction


_LOGGER = logging.getLogger(__name__)
_INPUT_SHAPE = [1, 224, 224, 3]
_OUTPUT_SHAPE = [1, 2]
_CLASSES = ["bueno", "defectuoso"]
_FILL = (114, 114, 114)


class Interpreter(Protocol):
    def allocate_tensors(self) -> None: ...

    def get_input_details(self) -> list[dict[str, object]]: ...

    def get_output_details(self) -> list[dict[str, object]]: ...

    def set_tensor(self, index: int, value: np.ndarray) -> None: ...

    def invoke(self) -> None: ...

    def get_tensor(self, index: int) -> np.ndarray: ...


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DetectorError("El contrato del modelo contiene campos duplicados.")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise DetectorError(f"El contrato del modelo no admite la constante {value}.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _letterbox(image: ImageFrame) -> ImageFrame:
    height, width = image.shape[:2]
    scale = 224 / max(height, width)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((224, 224, 3), _FILL, dtype=np.uint8)
    y = (224 - resized.shape[0]) // 2
    x = (224 - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


class LiteRTPredictor:
    """Clasifica una imagen BGR usando el modelo y contrato locales."""

    def __init__(
        self,
        model_path: Path,
        contract_path: Path | None = None,
        *,
        interpreter_factory: Callable[..., Interpreter] | None = None,
    ) -> None:
        self._model_path = model_path.resolve()
        self._contract_path = (
            contract_path.resolve()
            if contract_path is not None
            else self._model_path.with_name("contrato.json")
        )
        self._validate_model_and_contract()

        if interpreter_factory is None:
            try:
                from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
            except ImportError as error:
                raise DetectorError(
                    "LiteRT no está instalado; instale los requisitos compatibles con la Raspberry Pi."
                ) from error
            interpreter_factory = LiteRTInterpreter

        try:
            self._interpreter = interpreter_factory(model_path=str(self._model_path))
            self._interpreter.allocate_tensors()
            input_details = self._interpreter.get_input_details()
            output_details = self._interpreter.get_output_details()
        except (OSError, RuntimeError, ValueError) as error:
            raise DetectorError("No se pudo inicializar el modelo LiteRT local.") from error

        if len(input_details) != 1 or len(output_details) != 1:
            raise DetectorError("El modelo debe tener una entrada y una salida.")
        input_detail = input_details[0]
        output_detail = output_details[0]
        if (
            list(input_detail.get("shape", [])) != _INPUT_SHAPE
            or input_detail.get("dtype") != np.float32
            or list(output_detail.get("shape", [])) != _OUTPUT_SHAPE
            or output_detail.get("dtype") != np.float32
        ):
            raise DetectorError("Las formas o tipos de tensor no coinciden con contrato.json.")
        input_index = input_detail.get("index")
        output_index = output_detail.get("index")
        if (
            isinstance(input_index, bool)
            or not isinstance(input_index, int)
            or isinstance(output_index, bool)
            or not isinstance(output_index, int)
        ):
            raise DetectorError("El modelo proporciona índices de tensor no válidos.")
        self._input_index = input_index
        self._output_index = output_index

    def _validate_model_and_contract(self) -> None:
        if not self._model_path.is_file():
            raise DetectorError("No existe el archivo local del modelo LiteRT.")
        if not self._contract_path.is_file():
            raise DetectorError("No existe contrato.json junto al modelo (o en la ruta indicada).")
        try:
            contract = json.loads(
                self._contract_path.read_text(encoding="utf-8"),
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_constant,
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise DetectorError("No se pudo leer contrato.json.") from error

        if not isinstance(contract, dict):
            raise DetectorError("contrato.json debe contener un objeto JSON.")
        version = contract.get("version")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != 1
            or contract.get("estado") != "DEMO_NO_VALIDADO"
            or contract.get("modelo") != self._model_path.name
        ):
            raise DetectorError("El modelo no coincide con la versión DEMO esperada.")
        if contract.get("entrada") != {
            "forma": _INPUT_SHAPE,
            "tipo": "float32",
            "canales": "RGB",
            "rango": [0.0, 255.0],
            "normalizacion": "incluida en el modelo (MobileNetV3 include_preprocessing)",
            "preprocesado": (
                "ROI que encuadre un único azulejo con ~5% de margen; letterbox a "
                "224x224 conservando proporción, centrado, relleno RGB [114, 114, 114]"
            ),
        } or contract.get("salida") != {
            "forma": _OUTPUT_SHAPE,
            "tipo": "float32",
            "clases": _CLASSES,
            "activacion": "softmax",
        }:
            raise DetectorError("La entrada o salida no coincide con el contrato soportado.")
        try:
            model_sha256 = _sha256(self._model_path)
        except OSError as error:
            raise DetectorError("No se pudo leer el archivo local del modelo.") from error
        if contract.get("sha256") != model_sha256:
            raise DetectorError("La huella SHA-256 del modelo no coincide con contrato.json.")
        _LOGGER.warning(
            "Modelo DEMO_NO_VALIDADO cargado; no usar para operar la línea ni enviar avisos reales."
        )

    def predict(self, image: ImageFrame) -> Prediction:
        """Clasifica el recorte BGR y devuelve clase y probabilidad softmax."""
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise DetectorError("El recorte debe ser una imagen BGR uint8 no vacía.")
        try:
            rgb = cv2.cvtColor(_letterbox(image), cv2.COLOR_BGR2RGB)
        except cv2.error as error:
            raise DetectorError("Falló el preprocesado local de la imagen.") from error
        tensor = np.ascontiguousarray(rgb[np.newaxis], dtype=np.float32)
        try:
            self._interpreter.set_tensor(self._input_index, tensor)
            self._interpreter.invoke()
            output = np.asarray(self._interpreter.get_tensor(self._output_index))
        except (RuntimeError, ValueError) as error:
            raise DetectorError("Falló la inferencia LiteRT.") from error
        if output.shape != tuple(_OUTPUT_SHAPE) or output.dtype != np.float32:
            raise DetectorError("La inferencia devolvió una forma o tipo de salida no válido.")
        scores = output[0]
        if (
            not np.isfinite(scores).all()
            or np.any(scores < 0)
            or np.any(scores > 1)
            or not math.isclose(float(scores.sum()), 1.0, rel_tol=0.0, abs_tol=1e-3)
        ):
            raise DetectorError("La salida softmax no contiene probabilidades válidas.")
        index = int(np.argmax(scores))
        return Prediction(_CLASSES[index], float(scores[index]))
