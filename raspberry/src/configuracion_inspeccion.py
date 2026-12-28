"""Configuración local versionada de captura, ROI y episodios, sin secretos."""

import json
from dataclasses import dataclass
from pathlib import Path

from raspberry.src.detector import DetectorError
from raspberry.src.eventos_defecto import EpisodeConfiguration
from raspberry.src.visor_detector import ViewConfiguration, load_configuration


@dataclass(frozen=True)
class InspectionConfiguration:
    source: int | Path
    roi_path: Path
    view: ViewConfiguration
    episodes: EpisodeConfiguration


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DetectorError("La configuración contiene campos duplicados.")
        result[key] = value
    return result


def _reject_constant(_value: str) -> object:
    raise DetectorError("La configuración no admite constantes numéricas no finitas.")


def _local_path(value: object, directory: Path) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise DetectorError("Las rutas de configuración deben ser cadenas no vacías.")
    path = Path(value)
    if not path.is_absolute():
        path = directory / path
    path = path.resolve()
    if not path.is_file():
        raise DetectorError("No existe un archivo local requerido por la configuración.")
    return path


def load_inspection_configuration(path: Path) -> InspectionConfiguration:
    """Valida archivos y parámetros sin abrir dispositivos ni decodificar imágenes."""
    try:
        path = path.resolve()
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_constant,
        )
        if not isinstance(value, dict) or set(value) != {
            "version", "source", "roi_config", "episodes"
        }:
            raise DetectorError("Campos de configuración ausentes o desconocidos.")
        version = value["version"]
        if isinstance(version, bool) or not isinstance(version, int) or version != 1:
            raise DetectorError("La versión de configuración debe ser el entero 1.")

        source = value["source"]
        if not isinstance(source, dict):
            raise DetectorError("La fuente debe ser un objeto de configuración.")
        if source.get("kind") == "camera" and set(source) == {"kind", "index"}:
            index = source["index"]
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise DetectorError("El índice de cámara debe ser un entero no negativo.")
            configured_source: int | Path = index
        elif source.get("kind") == "video" and set(source) == {"kind", "path"}:
            configured_source = _local_path(source["path"], path.parent)
        else:
            raise DetectorError("La fuente debe ser camera/index o video/path, sin campos extra.")

        episodes = value["episodes"]
        if not isinstance(episodes, dict) or set(episodes) != {
            "defect_predictions", "good_predictions", "minimum_confidence"
        }:
            raise DetectorError("Los parámetros de episodios están incompletos o son desconocidos.")
        episode_configuration = EpisodeConfiguration(**episodes)
        roi_path = _local_path(value["roi_config"], path.parent)
        return InspectionConfiguration(
            configured_source, roi_path, load_configuration(roi_path), episode_configuration
        )
    except (OSError, UnicodeError, ValueError):
        raise DetectorError("No se pudo leer la configuración local de inspección.") from None
