"""Visor de encuadre local sin modelo, inferencia ni conexión a Telegram."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from raspberry.src.detector import DetectorError, ImageFrame, RegionOfInterest
from raspberry.src.video_source import FrameSource


WINDOW = "Encuadre del detector"
STATUS = "Modelo no disponible: sin deteccion | Telegram desconectado"


@dataclass(frozen=True)
class ViewConfiguration:
    frame_width: int
    frame_height: int
    roi: RegionOfInterest

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (self.frame_width, self.frame_height)
        ):
            raise DetectorError("La resolución guardada debe contener enteros positivos.")
        if (
            self.roi.x + self.roi.width > self.frame_width
            or self.roi.y + self.roi.height > self.frame_height
        ):
            raise DetectorError("La ROI queda fuera de la resolución configurada.")

    def validate_frame(self, frame: ImageFrame) -> None:
        if frame.shape[:2] != (self.frame_height, self.frame_width):
            raise DetectorError(
                "La resolución cambió: vuelva a seleccionar la ROI con --select-roi."
            )


def load_configuration(path: Path) -> ViewConfiguration:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise DetectorError(f"No se pudo leer la configuración de ROI: {error}") from None
    if (
        not isinstance(value, dict)
        or set(value) != {"frame_width", "frame_height", "roi"}
        or not isinstance(value["roi"], dict)
        or set(value["roi"]) != {"x", "y", "width", "height"}
    ):
        raise DetectorError("El archivo de configuración de ROI tiene un formato inválido.")
    return ViewConfiguration(
        value["frame_width"],
        value["frame_height"],
        RegionOfInterest(**value["roi"]),
    )


def save_configuration(path: Path, configuration: ViewConfiguration) -> None:
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(asdict(configuration), temporary, indent=2)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        raise DetectorError(f"No se pudo guardar la configuración de ROI: {error}") from None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def render_frame(frame: ImageFrame, configuration: ViewConfiguration | None) -> ImageFrame:
    image = frame.copy()
    if configuration is not None:
        configuration.validate_frame(frame)
        roi = configuration.roi
        cv2.rectangle(
            image, (roi.x, roi.y), (roi.x + roi.width - 1, roi.y + roi.height - 1),
            (0, 255, 255), 2,
        )
    image = cv2.copyMakeBorder(
        image, 70, 0, 0, max(0, 850 - frame.shape[1]),
        cv2.BORDER_CONSTANT, value=(0, 0, 0),
    )
    cv2.putText(image, STATUS, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(
        image, "Q/Esc: salir | Espacio: pausa de video",
        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
    )
    return image


def run_viewer(
    source: int | Path,
    configuration_path: Path,
    *,
    select_roi: bool = False,
) -> None:
    configuration = None if select_roi else load_configuration(configuration_path)
    try:
        with FrameSource(source) as frames:
            frame = frames.read()
            if frame is None:
                raise DetectorError("El vídeo no contiene fotogramas.")
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            print(STATUS)
            if select_roi:
                print("Dibuje la ROI; Enter/Espacio confirma y C cancela.")
                selected = cv2.selectROI(
                    WINDOW, frame.copy(), showCrosshair=True, fromCenter=False
                )
                x, y, width, height = (int(value) for value in selected)
                if width == 0 or height == 0:
                    print("Selección cancelada; no se modificó la configuración.")
                    return
                configuration = ViewConfiguration(
                    frame.shape[1], frame.shape[0], RegionOfInterest(x, y, width, height)
                )
                save_configuration(configuration_path, configuration)
                print(f"ROI guardada en: {configuration_path}")

            paused = False
            interval = 1 / frames.fps if frames.fps is not None else 0
            while frame is not None:
                started = time.monotonic()
                cv2.imshow(WINDOW, render_frame(frame, configuration))
                delay = 30 if paused else max(
                    1, round(1000 * (interval - (time.monotonic() - started)))
                )
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(
                    WINDOW, cv2.WND_PROP_VISIBLE
                ) < 1:
                    return
                if key == ord(" ") and isinstance(source, Path):
                    paused = not paused
                if not paused:
                    frame = frames.read()
            print("Fin del vídeo local; no se realizó detección.")
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--camera", type=int, help="Índice de cámara accesible por OpenCV.")
    sources.add_argument("--video", type=Path, help="Archivo de vídeo local de ensayo.")
    parser.add_argument("--config", type=Path, required=True, help="Archivo JSON de ROI.")
    parser.add_argument("--select-roi", action="store_true", help="Seleccionar y guardar ROI.")
    args = parser.parse_args()
    source = args.video if args.video is not None else args.camera
    try:
        run_viewer(source, args.config, select_roi=args.select_roi)
    except (DetectorError, cv2.error, OSError) as error:
        parser.exit(1, f"Error del visor: {error}\n")
    except KeyboardInterrupt:
        print("Visor detenido por el usuario.")


if __name__ == "__main__":
    main()
