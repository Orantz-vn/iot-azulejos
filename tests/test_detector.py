import threading
import unittest

import numpy as np

from raspberry.src.detector import (
    DetectorError,
    Prediction,
    RegionOfInterest,
    TileDetector,
    run_camera,
)


class FakePredictor:
    def __init__(self, prediction=None, error=None):
        self.prediction = prediction or Prediction("defectuoso", 0.8)
        self.error = error
        self.images = []

    def predict(self, image):
        self.images.append(image)
        if self.error is not None:
            raise self.error
        return self.prediction


class FakeCamera:
    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return self.frames.pop(0)

    def release(self):
        self.released = True


class DetectorTests(unittest.TestCase):
    def test_extracts_configured_roi_and_returns_prediction(self):
        frame = np.arange(6 * 8 * 3, dtype=np.uint8).reshape((6, 8, 3))
        predictor = FakePredictor(Prediction("bueno", 0.91))
        detector = TileDetector(RegionOfInterest(2, 1, 3, 4), predictor)

        result = detector.inspect(frame)

        self.assertEqual(result.roi, RegionOfInterest(2, 1, 3, 4))
        self.assertEqual(result.prediction, Prediction("bueno", 0.91))
        np.testing.assert_array_equal(predictor.images[0], frame[1:5, 2:5])
        self.assertTrue(predictor.images[0].flags.owndata)

    def test_roi_requires_nonnegative_coordinates_and_positive_dimensions(self):
        for roi in (
            (-1, 0, 2, 2),
            (0, -1, 2, 2),
            (0, 0, 0, 2),
            (0, 0, 2, 0),
        ):
            with self.subTest(roi=roi), self.assertRaises(DetectorError):
                RegionOfInterest(*roi)

    def test_roi_rejects_coordinates_outside_frame_without_predicting(self):
        predictor = FakePredictor()
        detector = TileDetector(RegionOfInterest(5, 0, 2, 2), predictor)

        with self.assertRaisesRegex(DetectorError, "fuera"):
            detector.inspect(np.zeros((4, 6, 3), dtype=np.uint8))

        self.assertEqual(predictor.images, [])

    def test_rejects_invalid_frames_without_predicting(self):
        predictor = FakePredictor()
        detector = TileDetector(RegionOfInterest(0, 0, 2, 2), predictor)

        for frame in (
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((2, 2, 4), dtype=np.uint8),
            np.zeros((2, 2, 3), dtype=np.float32),
            None,
        ):
            with self.subTest(frame_type=type(frame)), self.assertRaises(DetectorError):
                detector.inspect(frame)

        self.assertEqual(predictor.images, [])

    def test_propagates_predictor_failure_instead_of_reporting_good_tile(self):
        predictor = FakePredictor(error=RuntimeError("inferencia fallida"))
        detector = TileDetector(RegionOfInterest(0, 0, 2, 2), predictor)

        with self.assertRaisesRegex(RuntimeError, "inferencia fallida"):
            detector.inspect(np.zeros((2, 2, 3), dtype=np.uint8))

    def test_rejects_unexpected_predictor_result(self):
        detector = TileDetector(RegionOfInterest(0, 0, 2, 2), FakePredictor("bueno"))

        with self.assertRaisesRegex(DetectorError, "resultado no válido"):
            detector.inspect(np.zeros((2, 2, 3), dtype=np.uint8))

    def test_camera_loop_inspects_frames_and_releases_camera(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        camera = FakeCamera([(True, frame)])
        predictor = FakePredictor(Prediction("defectuoso", 0.75))
        detector = TileDetector(RegionOfInterest(0, 0, 2, 2), predictor)
        stop_event = threading.Event()
        results = []

        def capture_once(_camera_index):
            return camera

        def stop_after_result(result):
            results.append(result)
            stop_event.set()

        run_camera(
            detector,
            0,
            stop_event,
            stop_after_result,
            camera_factory=capture_once,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].prediction.label, "defectuoso")
        self.assertTrue(camera.released)

    def test_camera_open_failure_releases_camera_and_reports_error(self):
        camera = FakeCamera([], opened=False)
        detector = TileDetector(RegionOfInterest(0, 0, 1, 1), FakePredictor())

        with self.assertRaisesRegex(DetectorError, "abrir la cámara"):
            run_camera(
                detector,
                0,
                threading.Event(),
                lambda _result: None,
                camera_factory=lambda _index: camera,
            )

        self.assertTrue(camera.released)

    def test_camera_read_failure_releases_camera_and_reports_error(self):
        camera = FakeCamera([(False, None)])
        detector = TileDetector(RegionOfInterest(0, 0, 1, 1), FakePredictor())

        with self.assertRaisesRegex(DetectorError, "leer un fotograma"):
            run_camera(
                detector,
                0,
                threading.Event(),
                lambda _result: None,
                camera_factory=lambda _index: camera,
            )

        self.assertTrue(camera.released)


if __name__ == "__main__":
    unittest.main()
