"""Pruebas sintéticas y sin red de la demo de escritorio vídeo -> episodios -> Telegram."""

import contextlib
import errno
import hashlib
import io
import json
import logging
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from torchvision.models import mobilenet_v3_small

from entrenamiento import demo_video_telegram as demo
from raspberry.src.alertas_telegram import TelegramAlerter, TelegramConfigurationError
from entrenamiento.dataset.entrenar_clasificador import crear_transformacion
from entrenamiento.dataset.recortes import letterbox
from raspberry.src.detector import DetectorError, Prediction, RegionOfInterest
from raspberry.src.eventos_defecto import EpisodeConfiguration
from raspberry.src.visor_detector import ViewConfiguration, load_configuration, save_configuration


_NETWORK_GUARD = None


def setUpModule():
    # Cualquier intento de red real a través de requests hace fallar la prueba.
    global _NETWORK_GUARD
    _NETWORK_GUARD = patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError("Red real prohibida en pruebas"),
    )
    _NETWORK_GUARD.start()


def tearDownModule():
    _NETWORK_GUARD.stop()


DEFECT = Prediction("defectuoso", 0.9)
GOOD = Prediction("bueno", 0.9)


class FakeCapture:
    def __init__(self, frames, *, fps=25):
        self.frames = list(frames)
        self.fps = fps
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return len(self.frames) if prop == cv2.CAP_PROP_FRAME_COUNT else self.fps

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class SequencePredictor:
    def __init__(self, predictions):
        self.predictions = list(predictions)
        self.calls = 0

    def predict(self, crop):
        self.calls += 1
        value = self.predictions.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class RecordingAlerter:
    def __init__(self, result=True, error=None, gate=None):
        self.calls = []
        self.result = result
        self.error = error
        self.gate = gate
        self.closed = False

    def send_alert(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.gate is not None:
            self.gate.wait(5)
        if self.error is not None:
            raise self.error
        return self.result

    def close(self):
        self.closed = True


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"ok": True}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []
        self.get_calls = []
        self.closed = False

    def post(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def get(self, *args, **kwargs):
        self.get_calls.append((args, kwargs))
        raise AssertionError("getUpdates prohibido en la demo")

    def close(self):
        self.closed = True


class FixedLogits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor([logits], dtype=torch.float32)
        self.seen = []

    def forward(self, batch):
        self.seen.append((tuple(batch.shape), self.training, torch.is_inference_mode_enabled()))
        return self.logits


def synthetic_checkpoint(**changes):
    value = {
        "arquitectura": "mobilenet_v3_small",
        "clases": ["bueno", "defectuoso"],
        "estado": mobilenet_v3_small(weights=None, num_classes=2).state_dict(),
        "normalizacion_media": [0.485, 0.456, 0.406],
        "normalizacion_desviacion": [0.229, 0.224, 0.225],
        "entrada": [3, 224, 224],
    }
    value.update(changes)
    return {key: item for key, item in value.items() if item is not None}


class PreprocessingTests(unittest.TestCase):
    def test_matches_training_transform_after_letterbox(self):
        rng = np.random.default_rng(0)
        crop = rng.integers(0, 256, (90, 150, 3), dtype=np.uint8)
        tensor = demo.preprocesar(crop, demo.MEDIA, demo.DESVIACION)
        reference = crear_transformacion(False)(
            Image.fromarray(cv2.cvtColor(letterbox(crop, 224), cv2.COLOR_BGR2RGB))
        ).unsqueeze(0)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        torch.testing.assert_close(tensor, reference, rtol=0, atol=1e-6)

    def test_channel_order_is_rgb(self):
        crop = np.zeros((224, 224, 3), np.uint8)
        crop[..., 2] = 255  # rojo en BGR
        tensor = demo.preprocesar(crop, demo.MEDIA, demo.DESVIACION)
        self.assertAlmostEqual(tensor[0, 0, 0, 0].item(), (1 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(tensor[0, 2, 0, 0].item(), (0 - 0.406) / 0.225, places=5)

    def test_rejects_invalid_crops(self):
        for crop in (
            np.zeros((0, 10, 3), np.uint8),
            np.zeros((10, 10), np.uint8),
            np.zeros((10, 10, 3), np.float32),
            None,
        ):
            with self.subTest(crop=type(crop)), self.assertRaises(DetectorError):
                demo.preprocesar(crop, demo.MEDIA, demo.DESVIACION)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "modelo_sintetico.pth"

    def test_loads_synthetic_checkpoint_strictly_without_download(self):
        torch.save(synthetic_checkpoint(), self.path)
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("descarga")), \
                patch("entrenamiento.demo_video_telegram.torch.load", wraps=torch.load) as load:
            predictor = demo.cargar_predictor(self.path, umbral=0.5)
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertEqual(load.call_args.kwargs["map_location"], "cpu")
        self.assertFalse(predictor.modelo.training)
        prediction = predictor.predict(np.full((60, 120, 3), 128, np.uint8))
        self.assertIsInstance(prediction, Prediction)

    def test_rejects_contract_mismatches_with_safe_errors(self):
        state = mobilenet_v3_small(weights=None, num_classes=2).state_dict()
        state.pop("classifier.3.bias")
        wrong_head = mobilenet_v3_small(weights=None, num_classes=3).state_dict()
        cases = {
            "arquitectura": synthetic_checkpoint(arquitectura="resnet18"),
            "clases": synthetic_checkpoint(clases=["defectuoso", "bueno"]),
            "media": synthetic_checkpoint(normalizacion_media=[0.5, 0.5, 0.5]),
            "desviacion": synthetic_checkpoint(normalizacion_desviacion=[0.2, 0.2, 0.2]),
            "entrada": synthetic_checkpoint(entrada=[3, 256, 256]),
            "faltan_claves": synthetic_checkpoint(entrada=None),
            "clave_extra": {**synthetic_checkpoint(), "extra": 1},
            "estado_incompleto": synthetic_checkpoint(estado=state),
            "cabeza_3_clases": synthetic_checkpoint(estado=wrong_head),
            "no_dict": [1, 2, 3],
        }
        for name, checkpoint in cases.items():
            with self.subTest(name=name):
                torch.save(checkpoint, self.path)
                with self.assertRaises(DetectorError) as context:
                    demo.cargar_predictor(self.path, umbral=0.5)
                self.assertNotIn(str(self.directory), str(context.exception))

    def test_rejects_non_finite_weights(self):
        state = mobilenet_v3_small(weights=None, num_classes=2).state_dict()
        state["classifier.3.weight"][0, 0] = float("nan")
        torch.save(synthetic_checkpoint(estado=state), self.path)
        with self.assertRaisesRegex(DetectorError, "finit"):
            demo.cargar_predictor(self.path, umbral=0.5)

    def test_rejects_missing_corrupt_and_unsafe_pickles(self):
        with self.assertRaises(DetectorError) as context:
            demo.cargar_predictor(self.directory / "no_existe.pth", umbral=0.5)
        self.assertNotIn(str(self.directory), str(context.exception))
        self.path.write_bytes(b"no es un checkpoint")
        with self.assertRaises(DetectorError):
            demo.cargar_predictor(self.path, umbral=0.5)
        torch.save({"objeto": RecordingAlerter()}, self.path)
        with self.assertRaises(DetectorError):
            demo.cargar_predictor(self.path, umbral=0.5)

    def test_rejects_invalid_threshold(self):
        for value in (0, 1, -0.1, float("nan"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(DetectorError):
                demo.PredictorPyTorch(FixedLogits([0.0, 0.0]), umbral=value)


class PredictorTests(unittest.TestCase):
    def test_threshold_is_compatible_with_argmax_and_uses_inference_mode(self):
        crop = np.zeros((30, 40, 3), np.uint8)
        tie = FixedLogits([0.0, 0.0])
        self.assertEqual(demo.PredictorPyTorch(tie).predict(crop), Prediction("bueno", 0.5))
        self.assertEqual(tie.seen, [((1, 3, 224, 224), False, True)])
        defect = demo.PredictorPyTorch(FixedLogits([0.0, 2.0])).predict(crop)
        self.assertEqual(defect.label, "defectuoso")
        self.assertAlmostEqual(demo.score_defecto(defect), torch.sigmoid(torch.tensor(2.0)).item(), 6)
        good = demo.PredictorPyTorch(FixedLogits([2.0, 0.0])).predict(crop)
        self.assertEqual(good.label, "bueno")
        self.assertAlmostEqual(demo.score_defecto(good), 1 - torch.sigmoid(torch.tensor(2.0)).item(), 6)
        higher = demo.PredictorPyTorch(FixedLogits([0.0, 0.5]), umbral=0.7).predict(crop)
        self.assertEqual(higher.label, "bueno")

    def test_invalid_model_outputs_are_errors(self):
        crop = np.zeros((30, 40, 3), np.uint8)
        for logits in ([float("nan"), 0.0], [0.0, 0.0, 0.0]):
            with self.subTest(logits=logits), self.assertRaises(DetectorError):
                demo.PredictorPyTorch(FixedLogits(logits)).predict(crop)

    def test_real_model_a_offline_synthetic_inference(self):
        path = demo.MODELO_POR_DEFECTO
        if not path.is_file():
            self.skipTest("Modelo A local no disponible en este equipo.")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("descarga")):
            predictor = demo.cargar_predictor(path, umbral=0.5)
        rng = np.random.default_rng(1)
        for crop in (np.full((120, 240, 3), 128, np.uint8),
                     rng.integers(0, 256, (200, 100, 3), dtype=np.uint8)):
            prediction = predictor.predict(crop)
            self.assertIsInstance(prediction, Prediction)
            self.assertTrue(0 <= demo.score_defecto(prediction) <= 1)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)


class SendOnlyAlerterTests(unittest.TestCase):
    def make_alerter(self, session, **kwargs):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state_path = Path(directory.name) / "estado.json"
        self.control = FakeSession()
        return TelegramAlerter(
            "123456:example-token", "123456789", session=session,
            control_session=self.control, state_path=self.state_path,
            send_only=True, **kwargs,
        )

    def test_send_only_posts_plain_text_without_buttons_state_or_polling(self):
        session = FakeSession([FakeResponse()])
        alerter = self.make_alerter(session)
        self.assertTrue(alerter.send_alert("demo", "texto"))
        args, kwargs = session.calls[0]
        self.assertTrue(args[0].endswith("/sendMessage"))
        self.assertNotIn("reply_markup", kwargs["data"])
        self.assertNotIn("files", kwargs)
        self.assertTrue(kwargs["verify"])
        self.assertFalse(kwargs["allow_redirects"])
        with self.assertRaises(TelegramConfigurationError):
            alerter.poll_once()
        with self.assertRaises(TelegramConfigurationError):
            alerter.run_control_loop(threading.Event())
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "x.jpg"
            image.write_bytes(b"synthetic")
            with self.assertRaises(ValueError):
                alerter.send_alert("demo-2", "texto", image)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(self.control.calls + self.control.get_calls, [])
        self.assertFalse(self.state_path.exists())

    def test_send_only_ignores_existing_control_state_without_sending_notices(self):
        session = FakeSession([FakeResponse()])
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        state = Path(directory.name) / "estado.json"
        content = json.dumps({"paused_until": None, "update_offset": 7,
                              "pending_state_notices": ["aviso pendiente"]})
        state.write_text(content)
        alerter = TelegramAlerter("123456:example-token", "123456789", session=session,
                                  control_session=FakeSession(), state_path=state,
                                  send_only=True)
        self.assertTrue(alerter.send_alert("demo", "texto"))
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(state.read_text(), content)


class NotifierTests(unittest.TestCase):
    def test_sends_text_only_once_per_cooldown_and_never_photo_or_updates(self):
        session = FakeSession([FakeResponse(), FakeResponse()])
        control = FakeSession()
        alerter = TelegramAlerter("123456:example-token", "123456789", session=session,
                                  control_session=control, cooldown_seconds=60,
                                  send_only=True)
        notifier = demo.NotificadorTelegram(alerter)
        try:
            notifier.notificar(0.93)
            notifier.esperar()
            self.assertIn("ENVIADO", notifier.estado)
            notifier.notificar(0.95)
            notifier.esperar()
            self.assertIn("SUPRIMIDO", notifier.estado)
            self.assertIn("enfriamiento", notifier.estado)
        finally:
            notifier.cerrar()
        self.assertEqual(len(session.calls), 1)
        urls = [call[0][0] for call in session.calls + control.calls]
        self.assertFalse(any("sendPhoto" in url or "getUpdates" in url for url in urls))
        self.assertEqual(control.get_calls, [])
        self.assertTrue(session.closed)
        text = session.calls[0][1]["data"]["text"]
        self.assertIn("DEMO", text)
        self.assertIn("0.930", text)

    def test_timeout_after_bounded_retries_is_failure_not_success(self):
        session = FakeSession([requests.exceptions.Timeout()] * 3)
        alerter = TelegramAlerter("123456:example-token", "123456789", session=session,
                                  control_session=FakeSession(), send_only=True)
        notifier = demo.NotificadorTelegram(alerter)
        with patch("raspberry.src.alertas_telegram.time.sleep") as sleep:
            notifier.notificar(0.9)
            notifier.esperar()
        notifier.cerrar()
        self.assertEqual(len(session.calls), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertIn("FALLO", notifier.estado)
        self.assertNotIn("ENVIADO", notifier.estado)
        self.assertNotIn("example-token", notifier.estado)

    def test_unexpected_error_does_not_expose_its_message(self):
        alerter = RecordingAlerter(error=RuntimeError("123456:secreto en mensaje"))
        notifier = demo.NotificadorTelegram(alerter)
        notifier.notificar(0.9)
        notifier.esperar()
        notifier.cerrar()
        self.assertIn("FALLO", notifier.estado)
        self.assertNotIn("secreto", notifier.estado)
        self.assertTrue(alerter.closed)

    def test_second_episode_during_inflight_send_is_suppressed_and_gui_not_blocked(self):
        gate = threading.Event()
        alerter = RecordingAlerter(gate=gate)
        notifier = demo.NotificadorTelegram(alerter)
        try:
            notifier.notificar(0.9)
            self.assertIn("ENVIANDO", notifier.estado)
            notifier.notificar(0.9)
            self.assertIn("SUPRIMIDO", notifier.estado)
            self.assertIn("en curso", notifier.estado)
        finally:
            gate.set()
            notifier.cerrar()
        self.assertEqual(len(alerter.calls), 1)
        args, kwargs = alerter.calls[0]
        self.assertEqual(args, ())
        self.assertEqual(set(kwargs), {"event_id", "message"})
        self.assertIn("ENVIADO", notifier.estado)

    def test_alerter_returning_false_is_reported_as_suppressed(self):
        notifier = demo.NotificadorTelegram(RecordingAlerter(result=False))
        notifier.notificar(0.9)
        notifier.esperar()
        notifier.cerrar()
        self.assertIn("SUPRIMIDO", notifier.estado)


class DemoLoopTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.video = self.directory / "linea_privada_turno.avi"
        self.video.touch()
        self.roi_path = self.directory / "roi.json"
        self.frame = np.zeros((80, 120, 3), np.uint8)
        save_configuration(
            self.roi_path, ViewConfiguration(120, 80, RegionOfInterest(10, 10, 40, 30))
        )
        self.episodes = EpisodeConfiguration(3, 3, 0.0)

    def run_demo(self, predictions, keys, *, notifier=None, select=None, select_roi=False):
        capture = FakeCapture([self.frame.copy() for _ in predictions])
        predictor = SequencePredictor(predictions)
        texts = []
        output = io.StringIO()

        def put_text(image, text, *args, **kwargs):
            texts.append(text)
            return image

        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("entrenamiento.demo_video_telegram.cv2.namedWindow"), \
                patch("entrenamiento.demo_video_telegram.cv2.imshow") as show, \
                patch("entrenamiento.demo_video_telegram.cv2.putText", side_effect=put_text), \
                patch("entrenamiento.demo_video_telegram.cv2.getWindowProperty", return_value=1), \
                patch("entrenamiento.demo_video_telegram.cv2.waitKey", side_effect=keys), \
                patch("entrenamiento.demo_video_telegram.cv2.selectROI",
                      return_value=select or (0, 0, 0, 0)), \
                patch("entrenamiento.demo_video_telegram.cv2.destroyAllWindows") as close, \
                contextlib.redirect_stdout(output):
            try:
                result = demo.ejecutar_demo(
                    self.video, self.roi_path, predictor, episodios=self.episodes,
                    notificador=notifier, umbral=0.5, seleccionar_roi=select_roi,
                )
            finally:
                if notifier is not None:
                    notifier.cerrar()
        self.assertTrue(capture.released)
        close.assert_called_once()
        return result, predictor, texts, output.getvalue(), show

    def test_confirmed_episode_sends_one_text_alert_without_video_name(self):
        alerter = RecordingAlerter()
        notifier = demo.NotificadorTelegram(alerter)
        result, predictor, texts, output, show = self.run_demo(
            [DEFECT] * 5, [-1] * 5 + [ord("q")], notifier=notifier
        )
        self.assertTrue(result)
        self.assertEqual(predictor.calls, 5)
        self.assertEqual(len(alerter.calls), 1)
        self.assertNotIn("image_path", alerter.calls[0][1])
        message = alerter.calls[0][1]["message"]
        for visible in [message, output, *texts]:
            self.assertNotIn("linea_privada", visible)
            self.assertNotIn(str(self.directory), visible)
        self.assertTrue(any("DEMO" in text for text in texts))
        self.assertTrue(any("P(defectuoso)=0.900" in text for text in texts))
        self.assertTrue(any("CONFIRMADO" in text for text in texts))
        self.assertIn("ENVIADO", notifier.estado)
        self.assertGreater(show.call_count, 0)

    def test_without_telegram_flag_confirmation_is_shown_but_not_sent(self):
        result, _, texts, _, _ = self.run_demo([DEFECT] * 3, [-1] * 3 + [ord("q")])
        self.assertTrue(result)
        self.assertTrue(any("CONFIRMADO" in text and "no enviado" in text for text in texts))

    def test_pause_interrupts_streak_and_does_not_consume_frames(self):
        alerter = RecordingAlerter()
        notifier = demo.NotificadorTelegram(alerter)
        result, predictor, texts, _, _ = self.run_demo(
            [DEFECT] * 4, [-1, 32, 32, -1, -1, ord("q")], notifier=notifier
        )
        self.assertTrue(result)
        self.assertEqual(predictor.calls, 4)
        self.assertEqual(alerter.calls, [])
        self.assertTrue(any("PAUSA" in text for text in texts))

    def test_inference_error_is_visible_releases_resources_and_never_sends(self):
        alerter = RecordingAlerter()
        notifier = demo.NotificadorTelegram(alerter)
        result, predictor, texts, output, _ = self.run_demo(
            [DEFECT, DEFECT, RuntimeError("detalle privado"), DEFECT],
            [-1, -1, ord("q")], notifier=notifier,
        )
        self.assertFalse(result)
        self.assertEqual(predictor.calls, 3)
        self.assertEqual(alerter.calls, [])
        self.assertTrue(any("ERROR" in text for text in texts))
        self.assertNotIn("detalle privado", output + "".join(texts))

    def test_roi_selection_is_saved_and_reused(self):
        self.roi_path.unlink()
        result, predictor, _, _, _ = self.run_demo(
            [GOOD], [-1, ord("q")], select=(5, 6, 30, 20), select_roi=True
        )
        self.assertTrue(result)
        self.assertEqual(load_configuration(self.roi_path).roi, RegionOfInterest(5, 6, 30, 20))
        self.assertEqual(predictor.calls, 1)

    def test_cancelled_roi_selection_keeps_configuration_and_skips_inference(self):
        original = self.roi_path.read_bytes()
        result, predictor, _, _, _ = self.run_demo([GOOD], [], select_roi=True)
        self.assertTrue(result)
        self.assertEqual(predictor.calls, 0)
        self.assertEqual(self.roi_path.read_bytes(), original)

    def run_plain(self, capture, keys, predictor, *, window_visible=1):
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("entrenamiento.demo_video_telegram.cv2.namedWindow"), \
                patch("entrenamiento.demo_video_telegram.cv2.imshow"), \
                patch("entrenamiento.demo_video_telegram.cv2.getWindowProperty",
                      return_value=window_visible), \
                patch("entrenamiento.demo_video_telegram.cv2.waitKey", side_effect=keys), \
                patch("entrenamiento.demo_video_telegram.cv2.destroyAllWindows") as close, \
                contextlib.redirect_stdout(io.StringIO()):
            result = demo.ejecutar_demo(
                self.video, self.roi_path, predictor,
                episodios=self.episodes, notificador=None, umbral=0.5,
            )
        self.assertTrue(capture.released)
        close.assert_called_once()
        return result

    def test_capture_failure_is_error_not_end_of_video(self):
        capture = FakeCapture([self.frame.copy()])
        capture.get = lambda prop: 3 if prop == cv2.CAP_PROP_FRAME_COUNT else 25
        self.assertFalse(self.run_plain(capture, [-1, ord("q")], SequencePredictor([GOOD])))

    def test_escape_and_window_close_release_capture(self):
        for keys, visible in (([27], 1), ([-1], 0)):
            with self.subTest(keys=keys, visible=visible):
                capture = FakeCapture([self.frame.copy(), self.frame.copy()])
                self.assertTrue(self.run_plain(
                    capture, keys, SequencePredictor([GOOD, GOOD]), window_visible=visible
                ))

    def test_resolution_mismatch_is_error_and_releases(self):
        capture = FakeCapture([np.zeros((40, 60, 3), np.uint8)])
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("entrenamiento.demo_video_telegram.cv2.namedWindow"), \
                patch("entrenamiento.demo_video_telegram.cv2.destroyAllWindows") as close, \
                self.assertRaisesRegex(DetectorError, "resolución"):
            demo.ejecutar_demo(
                self.video, self.roi_path, SequencePredictor([]),
                episodios=self.episodes, notificador=None, umbral=0.5,
            )
        self.assertTrue(capture.released)
        close.assert_called_once()

    def test_rendering_does_not_modify_source_frame(self):
        frame = np.zeros((80, 120, 3), np.uint8)
        configuration = ViewConfiguration(120, 80, RegionOfInterest(10, 10, 40, 30))
        image = demo.renderizar(frame, configuration, DEFECT, ["DEMO", "linea"])
        self.assertEqual(np.count_nonzero(frame), 0)
        self.assertGreater(image.shape[0], frame.shape[0])


class MainTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.video = self.directory / "video.avi"
        self.video.touch()
        self.roi = self.directory / "roi.json"

    def call_main(self, *arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = demo.main(list(arguments))
        return code, output.getvalue()

    def check_roi_failure(self, *, selecting=False, target=None, error=None,
                          error_number=errno.EIO):
        """Ejecuta main y load/save reales; solo simula E/S, captura, GUI y emisor."""
        token = "999999:token_sintetico_no_real"
        private_name = "nombre_privado_sintetico"
        roi = self.directory / f"{private_name}_{token.replace(':', '_')}.json"
        original = None
        if target is not None:
            save_configuration(roi, ViewConfiguration(120, 80, RegionOfInterest(1, 1, 20, 20)))
            original = roi.read_bytes()
        capture = FakeCapture([np.zeros((80, 120, 3), np.uint8)])
        predictor = SequencePredictor([DEFECT] * 3)
        alerter = RecordingAlerter()
        stdout, stderr, logs = io.StringIO(), io.StringIO(), io.StringIO()
        handler = logging.StreamHandler(logs)
        root = logging.getLogger()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("entrenamiento.demo_video_telegram.cargar_predictor",
                                      return_value=predictor))
            stack.enter_context(patch("entrenamiento.demo_video_telegram.TelegramAlerter.from_environment",
                                      return_value=alerter))
            opened = stack.enter_context(patch("raspberry.src.video_source.cv2.VideoCapture",
                                               return_value=capture))
            stack.enter_context(patch("entrenamiento.demo_video_telegram.cv2.namedWindow"))
            show = stack.enter_context(patch("entrenamiento.demo_video_telegram.cv2.imshow"))
            stack.enter_context(patch("entrenamiento.demo_video_telegram.cv2.selectROI",
                                      return_value=(1, 1, 20, 20)))
            close = stack.enter_context(patch("entrenamiento.demo_video_telegram.cv2.destroyAllWindows"))
            if target is not None:
                # Incluye secretos sintéticos tanto en strerror como en filename.
                fault = error(
                    errno.EACCES if error is PermissionError else error_number,
                    f"{token} {private_name}", str(roi),
                )
                stack.enter_context(patch(target, side_effect=fault))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            arguments = ["--video", str(self.video), "--config", str(roi), "--telegram"]
            if selecting:
                arguments.append("--select-roi")
            code = demo.main(arguments)
        self.assertEqual(code, 1)
        category = "ROI_GUARDADO" if selecting else "ROI_LECTURA"
        self.assertIn(f"[{category}]", stderr.getvalue())
        for channel in (stdout.getvalue(), stderr.getvalue(), logs.getvalue()):
            for forbidden in (str(self.directory), str(roi), roi.name, private_name, token,
                              self.video.name):
                self.assertNotIn(forbidden, channel)
        self.assertEqual(predictor.calls, 0)
        self.assertEqual(alerter.calls, [])
        self.assertTrue(alerter.closed)
        show.assert_not_called()
        close.assert_called_once()
        if selecting:
            opened.assert_called_once()
            self.assertTrue(capture.released)
        else:
            opened.assert_not_called()
        if original is not None:
            self.assertEqual(roi.read_bytes(), original)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_missing_roi_is_sanitized_and_never_opens_capture_or_sends(self):
        self.check_roi_failure()

    def test_roi_read_permission_failure_is_sanitized(self):
        self.check_roi_failure(target="pathlib.Path.read_text", error=PermissionError)

    def test_roi_read_oserror_is_sanitized(self):
        self.check_roi_failure(target="pathlib.Path.read_text", error=OSError)

    def test_roi_write_permission_failure_is_sanitized_and_releases(self):
        self.check_roi_failure(selecting=True, target="raspberry.src.visor_detector.os.replace",
                               error=PermissionError)

    def test_roi_write_failure_is_sanitized_and_releases(self):
        self.check_roi_failure(selecting=True, target="raspberry.src.visor_detector.os.replace",
                               error=OSError)

    def test_roi_save_enospc_is_sanitized_cleans_temporary_and_preserves_original(self):
        # ENOSPC en fsync recorre el save real, su DetectorError y limpieza temporal.
        self.check_roi_failure(selecting=True, target="raspberry.src.visor_detector.os.fsync",
                               error=OSError, error_number=errno.ENOSPC)

    def test_help_disclaims_absolute_shutdown_deadline(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as result:
            demo.main(["--help"])
        self.assertEqual(result.exception.code, 0)
        help_text = " ".join(output.getvalue().split())
        self.assertIn("sin limite absoluto", help_text)
        self.assertIn("slow-drip", help_text)

    def test_model_load_failure_stops_before_opening_video_or_telegram(self):
        with patch("raspberry.src.video_source.cv2.VideoCapture") as capture, \
                patch("entrenamiento.demo_video_telegram.TelegramAlerter.from_environment") as telegram:
            code, output = self.call_main(
                "--video", str(self.video), "--config", str(self.roi),
                "--modelo", str(self.directory / "falta.pth"), "--telegram",
            )
        self.assertEqual(code, 1)
        capture.assert_not_called()
        telegram.assert_not_called()
        self.assertIn("modelo", output.lower())

    def test_telegram_configuration_error_is_explicit_without_fallback(self):
        with patch("entrenamiento.demo_video_telegram.cargar_predictor", return_value=object()), \
                patch("entrenamiento.demo_video_telegram.ejecutar_demo") as run, \
                patch.dict(os.environ, {"TELEGRAM_ALERTS_ENABLED": "false"}, clear=True):
            code, output = self.call_main(
                "--video", str(self.video), "--config", str(self.roi), "--telegram",
            )
        self.assertEqual(code, 1)
        run.assert_not_called()
        self.assertIn("Telegram", output)

    def test_telegram_flag_uses_send_only_environment_helper_and_closes(self):
        alerter = RecordingAlerter()
        with patch("entrenamiento.demo_video_telegram.cargar_predictor", return_value=object()), \
                patch("entrenamiento.demo_video_telegram.ejecutar_demo", return_value=True) as run, \
                patch("entrenamiento.demo_video_telegram.TelegramAlerter.from_environment",
                      return_value=alerter) as factory:
            code, _ = self.call_main(
                "--video", str(self.video), "--config", str(self.roi), "--telegram",
                "--enfriamiento", "45",
            )
        self.assertEqual(code, 0)
        self.assertEqual(factory.call_args.kwargs, {"send_only": True, "cooldown_seconds": 45.0})
        self.assertTrue(alerter.closed)
        self.assertEqual(run.call_args.kwargs["episodios"], EpisodeConfiguration(3, 3, 0.0))

    def test_without_flag_telegram_is_never_created(self):
        with patch("entrenamiento.demo_video_telegram.cargar_predictor", return_value=object()), \
                patch("entrenamiento.demo_video_telegram.ejecutar_demo", return_value=True) as run, \
                patch("entrenamiento.demo_video_telegram.TelegramAlerter") as telegram:
            code, _ = self.call_main("--video", str(self.video), "--config", str(self.roi))
        self.assertEqual(code, 0)
        telegram.assert_not_called()
        telegram.from_environment.assert_not_called()
        self.assertIsNone(run.call_args.kwargs["notificador"])

    def test_demo_error_returns_failure_and_still_closes_notifier(self):
        for outcome in (DetectorError("fallo sintético"), False):
            with self.subTest(outcome=outcome):
                alerter = RecordingAlerter()
                run = (
                    {"side_effect": outcome} if isinstance(outcome, Exception)
                    else {"return_value": outcome}
                )
                with patch("entrenamiento.demo_video_telegram.cargar_predictor", return_value=object()), \
                        patch("entrenamiento.demo_video_telegram.ejecutar_demo", **run), \
                        patch("entrenamiento.demo_video_telegram.TelegramAlerter.from_environment",
                              return_value=alerter):
                    code, _ = self.call_main(
                        "--video", str(self.video), "--config", str(self.roi), "--telegram",
                    )
                self.assertEqual(code, 1)
                self.assertTrue(alerter.closed)

    def test_invalid_parameters_are_rejected(self):
        for arguments in (
            ("--umbral", "1.5"), ("--umbral", "nan"), ("--confirmar", "0"),
            ("--rearmar", "-1"), ("--enfriamiento", "10"), ("--enfriamiento", "inf"),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit) as context:
                self.call_main("--video", str(self.video), "--config", str(self.roi), *arguments)
            self.assertEqual(context.exception.code, 2)

    def test_file_selector_used_only_without_video_and_cancel_does_nothing(self):
        with patch("entrenamiento.demo_video_telegram.elegir_video", return_value=None) as chooser, \
                patch("entrenamiento.demo_video_telegram.cargar_predictor") as load:
            code, _ = self.call_main("--config", str(self.roi))
        self.assertEqual(code, 0)
        chooser.assert_called_once()
        load.assert_not_called()

    def test_file_selector_returns_local_path(self):
        root = MagicMock()
        with patch("tkinter.Tk", return_value=root), \
                patch("tkinter.filedialog.askopenfilename", return_value=str(self.video)):
            self.assertEqual(demo.elegir_video(), self.video)
        root.destroy.assert_called_once()
        with patch("tkinter.Tk", return_value=root), \
                patch("tkinter.filedialog.askopenfilename", return_value=""):
            self.assertIsNone(demo.elegir_video())


if __name__ == "__main__":
    unittest.main()
