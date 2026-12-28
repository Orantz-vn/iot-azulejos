"""Comprobación de configuración y arranque bloqueado hasta disponer de predictor real."""

import argparse
import sys
import threading
from pathlib import Path

from src.configuracion_inspeccion import load_inspection_configuration
from src.coordinador_inspeccion import InspectionCoordinator
from src.detector import DetectorError
from src.eventos_defecto import EpisodeManager
from src.video_source import FrameSource


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON de configuración común.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validar sin abrir cámara ni GUI.")
    mode.add_argument("--run", action="store_true", help="Intentar iniciar la inspección.")
    args = parser.parse_args(argv)
    try:
        configuration = load_inspection_configuration(args.config)
        if args.check:
            print(
                "Configuración válida; no valida cámara, encuadre, códec ni modelo. "
                "Modelo no disponible. Telegram desconectado."
            )
            return 0
        coordinator = InspectionCoordinator(
            detector=None,
            episodes=EpisodeManager(configuration.episodes),
        )
        coordinator.run(FrameSource(configuration.source), threading.Event())
    except DetectorError as error:
        print(f"No se inició la inspección: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
