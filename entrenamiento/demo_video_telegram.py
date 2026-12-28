"""DEMO de escritorio, solo PC: vídeo local + ROI fija + modelo A PyTorch -> episodios -> Telegram texto.

Excepción de demo documentada en PROYECTO.md: usa el checkpoint PyTorch del
modelo A en el PC Windows. No sustituye la inferencia TFLite de producción, no
valida ninguna fase y la ROI fija no localiza piezas. No guarda imágenes; solo
envía texto a Telegram cuando se lanza explícitamente con --telegram.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small

from raspberry.src.alertas_telegram import TelegramAlertError, TelegramAlerter
from raspberry.src.coordinador_inspeccion import InspectionCoordinator, InspectionState
from entrenamiento.dataset.recortes import letterbox
from raspberry.src.detector import (
    DetectorError, ImageFrame, Prediction, Predictor, RegionOfInterest, TileDetector,
)
from raspberry.src.eventos_defecto import EpisodeConfiguration, EpisodeManager
from raspberry.src.video_source import FrameSource
from raspberry.src.visor_detector import ViewConfiguration, load_configuration, save_configuration


WINDOW = "DEMO PC azulejos - no validado"
MODELO_POR_DEFECTO = Path("data/entrenamiento_balanceado_20261103/modelo.pth")
# Contrato exacto que guarda entrenamiento/dataset/entrenar_clasificador.py.
CLASES = ["bueno", "defectuoso"]
MEDIA = (0.485, 0.456, 0.406)
DESVIACION = (0.229, 0.224, 0.225)
ENTRADA = [3, 224, 224]
CLAVES_CHECKPOINT = {
    "arquitectura", "clases", "estado",
    "normalizacion_media", "normalizacion_desviacion", "entrada",
}
# Una sola clave de deduplicación: el enfriamiento existente del emisor abarca
# todos los episodios de la sesión, no solo reenvíos del mismo episodio.
CLAVE_ENFRIAMIENTO = "demo-video-roi"
ENFRIAMIENTO_MINIMO = 30.0
AVISO_DEMO = "DEMO PC: modelo A PyTorch NO validado | ROI fija: no localiza piezas"


class ErrorLecturaROI(DetectorError):
    """Fallo de lectura/validación de ROI; no propaga detalles del visor."""


class ErrorGuardadoROI(DetectorError):
    """Fallo de guardado de ROI; no propaga detalles del visor."""


def preprocesar(
    recorte: ImageFrame, media: Sequence[float], desviacion: Sequence[float]
) -> torch.Tensor:
    """Letterbox 224 de recortes.py, BGR->RGB, /255 y Normalize, como en entrenamiento."""
    if (
        not isinstance(recorte, np.ndarray)
        or recorte.dtype != np.uint8
        or recorte.ndim != 3
        or recorte.shape[2] != 3
        or recorte.size == 0
    ):
        raise DetectorError("El recorte debe ser una imagen BGR uint8 no vacía.")
    rgb = cv2.cvtColor(letterbox(recorte, ENTRADA[1]), cv2.COLOR_BGR2RGB)
    valores = rgb.astype(np.float32) / np.float32(255)
    valores = (valores - np.asarray(media, np.float32)) / np.asarray(desviacion, np.float32)
    return torch.from_numpy(np.ascontiguousarray(valores.transpose(2, 0, 1))).unsqueeze(0)


def score_defecto(prediccion: Prediction) -> float:
    """Recupera P(defectuoso) de la confianza de la etiqueta elegida."""
    if prediccion.label == "defectuoso":
        return prediccion.confidence
    return 1 - prediccion.confidence


class PredictorPyTorch:
    """Clasifica la ROI: defectuoso si P(defectuoso) > umbral (0,5 equivale a argmax)."""

    def __init__(
        self,
        modelo: torch.nn.Module,
        umbral: float = 0.5,
        media: Sequence[float] = MEDIA,
        desviacion: Sequence[float] = DESVIACION,
    ) -> None:
        if (
            isinstance(umbral, bool)
            or not isinstance(umbral, (int, float))
            or not math.isfinite(umbral)
            or not 0 < umbral < 1
        ):
            raise DetectorError("El umbral debe ser un número finito entre 0 y 1, exclusivos.")
        self.modelo = modelo.eval()
        self.umbral = float(umbral)
        self._media = tuple(media)
        self._desviacion = tuple(desviacion)

    def predict(self, image: ImageFrame) -> Prediction:
        entrada = preprocesar(image, self._media, self._desviacion)
        with torch.inference_mode():
            salida = self.modelo(entrada)
        if (
            not isinstance(salida, torch.Tensor)
            or tuple(salida.shape) != (1, len(CLASES))
            or not bool(torch.isfinite(salida).all())
        ):
            raise DetectorError("El modelo devolvió una salida no válida.")
        probabilidad = float(torch.softmax(salida.float(), dim=1)[0, 1])
        if probabilidad > self.umbral:
            return Prediction("defectuoso", probabilidad)
        return Prediction("bueno", 1 - probabilidad)


def cargar_predictor(ruta: Path, *, umbral: float) -> PredictorPyTorch:
    """Carga el checkpoint con weights_only y estructura estricta; nunca descarga pesos."""
    if not Path(ruta).is_file():
        raise DetectorError("No existe el archivo del modelo indicado.")
    try:
        checkpoint: Any = torch.load(ruta, map_location="cpu", weights_only=True)
    except Exception:
        raise DetectorError(
            "No se pudo cargar el modelo de forma segura (weights_only)."
        ) from None
    if not isinstance(checkpoint, dict) or set(checkpoint) != CLAVES_CHECKPOINT:
        raise DetectorError("El checkpoint del modelo no tiene el formato de entrenamiento esperado.")
    if checkpoint["arquitectura"] != "mobilenet_v3_small":
        raise DetectorError("El modelo no es la arquitectura MobileNetV3 Small esperada.")
    if checkpoint["clases"] != CLASES:
        raise DetectorError("Las clases del modelo no son ['bueno', 'defectuoso'].")
    if (
        checkpoint["normalizacion_media"] != list(MEDIA)
        or checkpoint["normalizacion_desviacion"] != list(DESVIACION)
        or checkpoint["entrada"] != ENTRADA
    ):
        raise DetectorError("El preprocesamiento del modelo no coincide con el de entrenamiento.")
    estado = checkpoint["estado"]
    if not isinstance(estado, dict) or not all(
        isinstance(clave, str) and isinstance(valor, torch.Tensor)
        for clave, valor in estado.items()
    ):
        raise DetectorError("El estado del modelo no es un diccionario de tensores.")
    if not all(
        bool(torch.isfinite(valor).all()) for valor in estado.values() if valor.is_floating_point()
    ):
        raise DetectorError("El estado del modelo contiene valores no finitos.")
    modelo = mobilenet_v3_small(weights=None, num_classes=len(CLASES))
    try:
        modelo.load_state_dict(estado, strict=True)
    except (RuntimeError, TypeError, ValueError, KeyError):
        raise DetectorError(
            "El estado del modelo no coincide con MobileNetV3 Small de dos clases."
        ) from None
    modelo.requires_grad_(False)
    return PredictorPyTorch(modelo, umbral)


def formatear_aviso(score: float, ahora: datetime) -> str:
    """Texto sin imágenes, rutas, nombres de vídeo ni credenciales."""
    return (
        "DEMO PC (modelo A PyTorch, NO validado): episodio de posible azulejo "
        f"defectuoso confirmado en la ROI fija. P(defectuoso)={score:.3f}. "
        f"Hora local {ahora:%H:%M:%S}. Aviso de ensayo, no de producción; "
        "la ROI no localiza piezas."
    )


def _ascii(texto: str) -> str:
    # cv2.putText no dibuja caracteres acentuados.
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


class NotificadorTelegram:
    """Envía en un único hilo para no congelar la GUI y expone el estado real."""

    def __init__(self, alerter: TelegramAlerter) -> None:
        self._alerter = alerter
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="demo-telegram")
        self._pendiente: Future[bool] | None = None
        self.estado = "Telegram: ACTIVO solo texto, sin envios todavia"

    @property
    def ocupado(self) -> bool:
        return self._pendiente is not None and not self._pendiente.done()

    def notificar(self, score: float) -> None:
        self.actualizar()
        if self._pendiente is not None:
            self._cambiar("Telegram: SUPRIMIDO (envio anterior en curso)")
            return
        # Nunca se pasa image_path: la demo no envía fotos.
        self._pendiente = self._executor.submit(
            self._alerter.send_alert,
            event_id=CLAVE_ENFRIAMIENTO,
            message=formatear_aviso(score, datetime.now()),
        )
        self._cambiar("Telegram: ENVIANDO...")

    def actualizar(self) -> None:
        if self._pendiente is None or not self._pendiente.done():
            return
        futuro, self._pendiente = self._pendiente, None
        hora = datetime.now().strftime("%H:%M:%S")
        try:
            enviado = futuro.result()
        except TelegramAlertError:
            estado = f"Telegram: FALLO de envio {hora}"
        except Exception:
            # Excepción inesperada: no mostrar su texto, podría contener datos sensibles.
            estado = f"Telegram: FALLO inesperado {hora}"
        else:
            estado = (
                f"Telegram: ENVIADO {hora} (API acepto; no implica lectura)"
                if enviado else f"Telegram: SUPRIMIDO {hora} (enfriamiento)"
            )
        self._cambiar(estado)

    def esperar(self, timeout: float | None = None) -> None:
        if self._pendiente is not None:
            wait([self._pendiente], timeout)
        self.actualizar()

    def cerrar(self) -> None:
        try:
            if self.ocupado:
                print("Esperando el envio en curso; sin limite absoluto de tiempo de cierre...")
            self._executor.shutdown(wait=True)
            self.actualizar()
        finally:
            self._alerter.close()

    def _cambiar(self, estado: str) -> None:
        if estado != self.estado:
            self.estado = estado
            print(estado)


def renderizar(
    fotograma: ImageFrame,
    configuracion: ViewConfiguration,
    prediccion: Prediction | None,
    lineas: Sequence[str],
) -> ImageFrame:
    """Dibuja sobre una copia; el fotograma original no se modifica ni se guarda."""
    imagen = fotograma.copy()
    roi = configuracion.roi
    if prediccion is None:
        color = (0, 255, 255)
    elif prediccion.label == "defectuoso":
        color = (0, 0, 255)
    else:
        color = (0, 200, 0)
    cv2.rectangle(
        imagen, (roi.x, roi.y), (roi.x + roi.width - 1, roi.y + roi.height - 1), color, 2
    )
    imagen = cv2.copyMakeBorder(
        imagen, 22 * len(lineas) + 10, 0, 0, max(0, 900 - fotograma.shape[1]),
        cv2.BORDER_CONSTANT, value=(0, 0, 0),
    )
    for indice, linea in enumerate(lineas):
        cv2.putText(
            imagen, _ascii(linea), (10, 20 + 22 * indice),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
        )
    return imagen


def _seleccionar_roi(fotograma: ImageFrame, ruta_roi: Path) -> ViewConfiguration | None:
    print("Dibuje la ROI; Enter/Espacio confirma y C cancela.")
    x, y, ancho, alto = (
        int(valor) for valor in cv2.selectROI(
            WINDOW, fotograma.copy(), showCrosshair=True, fromCenter=False
        )
    )
    if ancho == 0 or alto == 0:
        return None
    configuracion = ViewConfiguration(
        fotograma.shape[1], fotograma.shape[0], RegionOfInterest(x, y, ancho, alto)
    )
    try:
        save_configuration(ruta_roi, configuracion)
    except (DetectorError, OSError):
        raise ErrorGuardadoROI from None
    print("ROI guardada; reutilícela omitiendo --select-roi.")
    return configuracion


def ejecutar_demo(
    video: Path,
    ruta_roi: Path,
    predictor: Predictor,
    *,
    episodios: EpisodeConfiguration,
    notificador: NotificadorTelegram | None,
    umbral: float,
    seleccionar_roi: bool = False,
) -> bool:
    """Reproduce el vídeo e inspecciona cada fotograma; devuelve False si hubo error."""
    try:
        configuracion = None
        if not seleccionar_roi:
            try:
                configuracion = load_configuration(ruta_roi)
            except (DetectorError, OSError):
                raise ErrorLecturaROI from None
        with FrameSource(video) as fotogramas:
            fotograma = fotogramas.read()
            if fotograma is None:
                raise DetectorError("El vídeo no contiene fotogramas.")
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            if configuracion is None:
                configuracion = _seleccionar_roi(fotograma, ruta_roi)
                if configuracion is None:
                    print("Selección cancelada; no se modificó la ROI ni se ejecutó inferencia.")
                    return True
            configuracion.validate_frame(fotograma)
            return _bucle(
                fotogramas, fotograma, configuracion, predictor,
                episodios, notificador, umbral,
            )
    finally:
        cv2.destroyAllWindows()


def _bucle(
    fotogramas: FrameSource,
    fotograma: ImageFrame,
    configuracion: ViewConfiguration,
    predictor: Predictor,
    episodios: EpisodeConfiguration,
    notificador: NotificadorTelegram | None,
    umbral: float,
) -> bool:
    gestor = EpisodeManager(episodios)
    coordinador = InspectionCoordinator(TileDetector(configuracion.roi, predictor), gestor)
    intervalo = 1 / fotogramas.fps if fotogramas.fps else 0
    pausado = terminado = False
    procesar = True
    error: str | None = None
    prediccion: Prediction | None = None
    confirmados = 0
    sin_telegram = "Telegram: DESACTIVADO (sin --telegram; no se envia nada)"

    while True:
        inicio = time.monotonic()
        if procesar:
            procesar = False
            try:
                configuracion.validate_frame(fotograma)
                resultado = coordinador.process(fotograma)
            except DetectorError:
                if coordinador.state != InspectionState.ERROR:
                    gestor.report_error()
                error = "Fallo de inspeccion (ROI o inferencia)."
                prediccion = None
                print(f"ERROR: {error} No se envía ningún aviso.")
            else:
                prediccion = resultado.inspection.prediction
                if resultado.event is not None:
                    confirmados += 1
                    score = score_defecto(resultado.event.prediction)
                    print(f"Episodio CONFIRMADO #{confirmados}: P(defectuoso)={score:.3f}.")
                    if notificador is not None:
                        notificador.notificar(score)
                    else:
                        sin_telegram = (
                            "Telegram: DESACTIVADO - episodio CONFIRMADO no enviado (sin --telegram)"
                        )
        if notificador is not None:
            notificador.actualizar()

        if prediccion is None:
            linea_score = f"P(defectuoso)=--- umbral={umbral:.2f}"
        else:
            linea_score = (
                f"P(defectuoso)={score_defecto(prediccion):.3f} umbral={umbral:.2f} "
                f"-> {prediccion.label}"
            )
        episodio = "EPISODIO CONFIRMADO" if gestor.episode_active else "sin episodio activo"
        if error is not None:
            control = f"ERROR: {error} Inspeccion detenida, sin envio. Q/Esc cierra."
        elif terminado:
            control = "FIN DEL VIDEO. Q/Esc cierra."
        elif pausado:
            control = "PAUSA: rachas interrumpidas. Espacio reanuda, Q/Esc sale."
        else:
            control = "Espacio: pausa | Q/Esc: salir"
        lineas = [
            AVISO_DEMO,
            f"{linea_score} | {episodio} | episodios: {confirmados}",
            notificador.estado if notificador is not None else sin_telegram,
            control,
        ]
        cv2.imshow(WINDOW, renderizar(fotograma, configuracion, prediccion, lineas))

        activo = not (pausado or terminado or error is not None)
        espera = (
            max(1, round(1000 * (intervalo - (time.monotonic() - inicio)))) if activo else 30
        )
        tecla = cv2.waitKey(espera) & 0xFF
        if tecla in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if tecla == ord(" ") and not terminado and error is None:
            pausado = not pausado
            if pausado:
                # Las predicciones antes y después de la pausa no son consecutivas.
                gestor.interrupt_streaks()
        if pausado or terminado or error is not None:
            continue
        try:
            siguiente = fotogramas.read()
        except DetectorError:
            gestor.report_error()
            error = "Fallo de lectura de fotograma."
            print(f"ERROR: {error} No se envía ningún aviso.")
            continue
        if siguiente is None:
            terminado = True
            print("Fin del vídeo local.")
        else:
            fotograma = siguiente
            procesar = True
    return error is None


def elegir_video() -> Path | None:
    """Selector de archivo local (tkinter); devuelve None si se cancela."""
    import tkinter
    from tkinter import filedialog

    raiz = tkinter.Tk()
    raiz.withdraw()
    try:
        nombre = filedialog.askopenfilename(
            parent=raiz,
            title="Elegir vídeo local autorizado",
            filetypes=[("Vídeos", "*.mp4 *.avi *.mov *.mkv"), ("Todos los archivos", "*.*")],
        )
    finally:
        raiz.destroy()
    return Path(nombre) if nombre else None


def _umbral(texto: str) -> float:
    valor = float(texto)
    if not math.isfinite(valor) or not 0 < valor < 1:
        raise argparse.ArgumentTypeError("debe estar entre 0 y 1, exclusivos")
    return valor


def _entero_positivo(texto: str) -> int:
    valor = int(texto)
    if valor < 1:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return valor


def _enfriamiento(texto: str) -> float:
    valor = float(texto)
    if not math.isfinite(valor) or valor < ENFRIAMIENTO_MINIMO:
        raise argparse.ArgumentTypeError(f"debe ser finito y >= {ENFRIAMIENTO_MINIMO:g} s")
    return valor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Vídeo local; si se omite, abre un selector.")
    parser.add_argument("--config", type=Path, required=True, help="JSON de ROI del visor.")
    parser.add_argument("--select-roi", action="store_true", help="Seleccionar y guardar ROI.")
    parser.add_argument("--modelo", type=Path, default=MODELO_POR_DEFECTO)
    parser.add_argument("--umbral", type=_umbral, default=0.5, help="P(defectuoso) > umbral.")
    parser.add_argument("--confirmar", type=_entero_positivo, default=3)
    parser.add_argument("--rearmar", type=_entero_positivo, default=3)
    parser.add_argument("--enfriamiento", type=_enfriamiento, default=60.0, help="Segundos, >= 30.")
    parser.add_argument(
        "--telegram", action="store_true",
        help=(
            "Enviar avisos REALES de solo texto con la configuración de entorno existente. "
            "Al cerrar espera al envio (shutdown wait=True), sin limite absoluto: "
            "los timeouts de requests no limitan la duracion total ante slow-drip."
        ),
    )
    args = parser.parse_args(argv)
    # Evita que un DEBUG heredado de urllib3 escriba URLs con el token.
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    print(AVISO_DEMO)

    notificador: NotificadorTelegram | None = None
    try:
        video = args.video
        if video is None:
            video = elegir_video()
            if video is None:
                print("No se eligió ningún vídeo; no se ejecutó nada.")
                return 0
        predictor = cargar_predictor(args.modelo, umbral=args.umbral)
        if args.telegram:
            notificador = NotificadorTelegram(TelegramAlerter.from_environment(
                send_only=True, cooldown_seconds=args.enfriamiento,
            ))
            print("Telegram ACTIVO: se enviarán mensajes REALES de solo texto al chat configurado.")
        else:
            print("Telegram desactivado: no se envía nada (use --telegram para enviar).")
        correcto = ejecutar_demo(
            video, args.config, predictor,
            episodios=EpisodeConfiguration(args.confirmar, args.rearmar, 0.0),
            notificador=notificador, umbral=args.umbral, seleccionar_roi=args.select_roi,
        )
    except ErrorLecturaROI:
        print("Error de la demo [ROI_LECTURA]: no se pudo leer o validar la ROI.", file=sys.stderr)
        return 1
    except ErrorGuardadoROI:
        print("Error de la demo [ROI_GUARDADO]: no se pudo guardar la ROI.", file=sys.stderr)
        return 1
    except DetectorError:
        print("Error de la demo [DETECCION]: fallo de modelo, captura o configuración.", file=sys.stderr)
        return 1
    except TelegramAlertError:
        print("Error de la demo [TELEGRAM]: fallo de configuración o envío de Telegram.", file=sys.stderr)
        return 1
    except cv2.error:
        print("Error de la demo [OPENCV]: fallo de procesamiento o interfaz.", file=sys.stderr)
        return 1
    except OSError:
        print("Error de la demo [E/S]: fallo de entrada/salida.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Demo detenida por el usuario.")
        return 1
    finally:
        if notificador is not None:
            notificador.cerrar()
    return 0 if correcto else 1


if __name__ == "__main__":
    raise SystemExit(main())
