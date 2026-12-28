"""Valida la configuración y ejecuta la inspección con el predictor LiteRT."""

import argparse
import sys
import threading
from pathlib import Path

from raspberry.src.configuracion_inspeccion import load_inspection_configuration
from raspberry.src.coordinador_inspeccion import InspectionCoordinator
from raspberry.src.detector import DetectorError, TileDetector
from raspberry.src.eventos_defecto import EpisodeManager
from raspberry.src.predictor_tflite import LiteRTPredictor
from raspberry.src.video_source import FrameSource


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON de configuración común.")
    parser.add_argument("--model", type=Path, help="Ruta local a clasificador_azulejos.tflite.")
    parser.add_argument(
        "--contract", type=Path, help="Ruta local a contrato.json (por defecto, junto al modelo)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validar sin abrir cámara ni GUI.")
    mode.add_argument("--run", action="store_true", help="Intentar iniciar la inspección.")
    args = parser.parse_args(argv)
    try:
        configuration = load_inspection_configuration(args.config)
        if args.check:
            print(
                "Configuración válida; no valida cámara, encuadre, códec ni modelo. "
                "El modelo no se carga en modo --check. Telegram desconectado."
            )
            return 0
        if args.model is None:
            raise DetectorError("Modelo no disponible: indique --model para iniciar la inspección.")
        predictor = LiteRTPredictor(args.model, args.contract)
        coordinator = InspectionCoordinator(
            detector=TileDetector(configuration.view.roi, predictor),
            episodes=EpisodeManager(configuration.episodes),
        )
        coordinator.run(FrameSource(configuration.source), threading.Event())
    except DetectorError as error:
        print(f"No se inició la inspección: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
