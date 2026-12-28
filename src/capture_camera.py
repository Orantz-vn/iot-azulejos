"""Captura una imagen de una cámara y la guarda localmente para pruebas."""

import argparse
from datetime import datetime
from pathlib import Path

import cv2


def capture_image(camera_index: int, output_dir: Path) -> Path:
    """Capture one frame and return the path of the saved image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"No se pudo abrir la cámara con índice {camera_index}.")

    try:
        success, frame = camera.read()
        if not success or frame is None:
            raise RuntimeError("La cámara se abrió, pero no se pudo capturar una imagen.")

        filename = datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f.jpg")
        image_path = output_dir / filename
        if not cv2.imwrite(str(image_path), frame):
            raise RuntimeError(f"No se pudo guardar la captura en {image_path}.")
        return image_path
    finally:
        camera.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Captura una imagen de la cámara y la guarda en disco."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice de la cámara (por defecto: 0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "captures",
        help="Directorio local de salida (por defecto: data/captures).",
    )
    args = parser.parse_args()

    try:
        image_path = capture_image(args.camera, args.output_dir)
    except (OSError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Captura guardada localmente: {image_path}")


if __name__ == "__main__":
    main()
