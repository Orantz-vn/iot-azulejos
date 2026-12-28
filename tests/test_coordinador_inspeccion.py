import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from raspberry.src.coordinador_inspeccion import InspectionCoordinator, InspectionState
from raspberry.src.detector import DetectorError, Prediction, RegionOfInterest, TileDetector
from raspberry.src.eventos_defecto import EpisodeManager
from raspberry.src.video_source import FrameSource


class FakeCapture:
    def __init__(self, count, opened=True):
        self.count = count
        self.opened = opened
        self.released = False
        self.reads = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.count if prop == cv2.CAP_PROP_FRAME_COUNT else 25

    def read(self):
        self.reads += 1
        return True, np.zeros((4, 6, 3), np.uint8)

    def release(self):
        self.released = True


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((4, 6, 3), np.uint8)
        self.defect = Prediction("defectuoso", 0.9)
        self.good = Prediction("bueno", 0.9)
        self.predictor = Mock()
        self.predictor.predict.return_value = self.defect
        self.episodes = EpisodeManager()
        self.coordinator = InspectionCoordinator(
            TileDetector(RegionOfInterest(1, 1, 3, 2), self.predictor), self.episodes
        )

    def test_confirm_rearm_and_new_event_through_real_detector(self):
        self.predictor.predict.side_effect = (
            [self.defect] * 5 + [self.good] * 3 + [self.defect] * 3
        )
        with self.assertLogs("raspberry.src.coordinador_inspeccion", level="INFO") as logs:
            results = [self.coordinator.process(self.frame) for _ in range(11)]
        events = [result.event for result in results if result.event is not None]
        self.assertEqual(len(events), 2)
        self.assertNotEqual(events[0].event_id, events[1].event_id)
        self.assertEqual(results[1].state, InspectionState.INSPECTING)
        self.assertEqual(results[2].state, InspectionState.EPISODE_CONFIRMED)
        self.assertEqual(results[7].state, InspectionState.INSPECTING)
        self.assertEqual(self.predictor.predict.call_args.args[0].shape, (2, 3, 3))
        self.assertEqual(sum("event_id=" in line for line in logs.output), 2)

    def test_no_model_does_not_open_source_or_emit_results(self):
        coordinator = InspectionCoordinator(None)
        source = Mock()
        consumer = Mock()
        with self.assertLogs("raspberry.src.coordinador_inspeccion", level="WARNING"):
            with self.assertRaisesRegex(DetectorError, "Modelo no disponible"):
                coordinator.run(source, threading.Event(), consumer)
            with self.assertRaises(DetectorError):
                coordinator.process(self.frame)
        self.assertEqual(coordinator.state, InspectionState.NO_MODEL)
        source.assert_not_called()
        self.assertEqual(source.mock_calls, [])
        consumer.assert_not_called()

    def test_inference_failure_resets_confirmation_and_hides_private_message(self):
        self.coordinator.process(self.frame)
        self.coordinator.process(self.frame)
        self.predictor.predict.side_effect = RuntimeError("PRIVATE token image.jpg")
        with self.assertLogs(level="ERROR") as logs:
            with self.assertRaises(DetectorError) as raised:
                self.coordinator.process(self.frame)
        self.assertNotIn("PRIVATE", str(raised.exception))
        self.assertNotIn("PRIVATE", "\n".join(logs.output))
        self.assertEqual(self.coordinator.state, InspectionState.ERROR)
        self.assertIsNone(self.episodes.update(self.defect))
        self.assertIsNone(self.episodes.update(self.defect))
        self.assertIsNotNone(self.episodes.update(self.defect))
        with self.assertRaisesRegex(DetectorError, "Sesión en error"):
            self.coordinator.process(self.frame)

    def test_failure_does_not_rearm_active_episode(self):
        for _ in range(3):
            self.coordinator.process(self.frame)
        self.predictor.predict.side_effect = RuntimeError("failed")
        with self.assertLogs(level="ERROR"), self.assertRaises(DetectorError):
            self.coordinator.process(self.frame)
        self.assertTrue(self.episodes.episode_active)

    def test_video_session_emits_event_releases_source_and_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "synthetic.avi"
            video.touch()
            capture = FakeCapture(5)
            source = FrameSource(video, capture_factory=lambda _: capture)
            results = []
            self.coordinator.run(source, threading.Event(), results.append)
        self.assertEqual(sum(result.event is not None for result in results), 1)
        self.assertEqual(capture.reads, 5)
        self.assertTrue(capture.released)
        self.assertEqual(self.coordinator.state, InspectionState.STOPPED)
        with self.assertRaisesRegex(DetectorError, "nueva sesión"):
            self.coordinator.run(source, threading.Event())

    def test_camera_stop_event_stops_without_an_extra_read(self):
        capture = FakeCapture(0)
        stop = threading.Event()
        source = FrameSource(0, camera_factory=lambda _: capture)
        self.coordinator.run(source, stop, lambda _: stop.set())
        self.assertEqual(capture.reads, 1)
        self.assertTrue(capture.released)
        self.assertEqual(self.coordinator.state, InspectionState.STOPPED)

    def test_capture_failure_breaks_streak_and_releases_source(self):
        capture = FakeCapture(0)
        capture.read = Mock(side_effect=[
            (True, self.frame), (True, self.frame), (False, None)
        ])
        source = FrameSource(0, camera_factory=lambda _: capture)
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(DetectorError, "captura"):
            self.coordinator.run(source, threading.Event())
        self.assertTrue(capture.released)
        self.assertEqual(self.coordinator.state, InspectionState.ERROR)
        self.assertIsNone(self.episodes.update(self.defect))

    def test_open_failure_is_explicit(self):
        capture = FakeCapture(0, opened=False)
        source = FrameSource(0, camera_factory=lambda _: capture)
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(DetectorError, "apertura"):
            self.coordinator.run(source, threading.Event())
        self.assertTrue(capture.released)
        self.assertEqual(self.coordinator.state, InspectionState.ERROR)

    def test_predictor_failure_in_loop_releases_source_and_calls_no_consumer(self):
        capture = FakeCapture(0)
        source = FrameSource(0, camera_factory=lambda _: capture)
        self.predictor.predict.side_effect = ValueError("private")
        consumer = Mock()
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(DetectorError, "inferencia"):
            self.coordinator.run(source, threading.Event(), consumer)
        self.assertTrue(capture.released)
        consumer.assert_not_called()

    def test_consumer_failure_is_not_reported_as_model_success(self):
        capture = FakeCapture(0)
        source = FrameSource(0, camera_factory=lambda _: capture)
        consumer = Mock(side_effect=RuntimeError("private"))
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(
            DetectorError, "consumidor_resultados"
        ):
            self.coordinator.run(source, threading.Event(), consumer)
        self.assertTrue(capture.released)
        self.assertEqual(self.coordinator.state, InspectionState.ERROR)


if __name__ == "__main__":
    unittest.main()
