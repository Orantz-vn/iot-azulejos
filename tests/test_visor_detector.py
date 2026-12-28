import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from raspberry.src.detector import DetectorError, RegionOfInterest
from raspberry.src.video_source import FrameSource
from raspberry.src.visor_detector import (
    STATUS,
    ViewConfiguration,
    load_configuration,
    render_frame,
    run_viewer,
    save_configuration,
)


class FakeCapture:
    def __init__(self, frames=(), *, opened=True, count=2, fps=25):
        self.frames = iter(frames)
        self.opened = opened
        self.count = count
        self.fps = fps
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.count if prop == cv2.CAP_PROP_FRAME_COUNT else self.fps

    def read(self):
        return next(self.frames, (False, None))

    def release(self):
        self.released = True


class ViewerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.video = self.directory / "synthetic.avi"
        self.video.touch()
        self.config_path = self.directory / "roi.json"
        self.frame = np.zeros((80, 120, 3), np.uint8)
        self.configuration = ViewConfiguration(120, 80, RegionOfInterest(10, 10, 40, 30))

    def test_configuration_round_trip_without_images(self):
        save_configuration(self.config_path, self.configuration)
        self.assertEqual(load_configuration(self.config_path), self.configuration)
        self.assertEqual(
            set(json.loads(self.config_path.read_text())),
            {"frame_width", "frame_height", "roi"},
        )

    def test_invalid_configuration_is_not_silently_accepted(self):
        for value in (
            {},
            {"frame_width": True, "frame_height": 80,
             "roi": {"x": 0, "y": 0, "width": 20, "height": 20}},
            {"frame_width": 120, "frame_height": 80,
             "roi": {"x": 100, "y": 0, "width": 40, "height": 20}},
        ):
            with self.subTest(value=value):
                self.config_path.write_text(json.dumps(value))
                with self.assertRaises(DetectorError):
                    load_configuration(self.config_path)
        self.config_path.write_text("{")
        with self.assertRaises(DetectorError):
            load_configuration(self.config_path)

    def test_resolution_change_requires_new_selection(self):
        with self.assertRaisesRegex(DetectorError, "resolución"):
            self.configuration.validate_frame(np.zeros((100, 120, 3), np.uint8))

    def test_save_failure_preserves_existing_configuration_and_cleans_temporary(self):
        save_configuration(self.config_path, self.configuration)
        original = self.config_path.read_bytes()
        with patch("raspberry.src.visor_detector.os.replace", side_effect=OSError("disk")):
            with self.assertRaises(DetectorError):
                save_configuration(self.config_path, self.configuration)
        self.assertEqual(self.config_path.read_bytes(), original)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_render_preserves_original_and_displays_no_model_status(self):
        with patch("raspberry.src.visor_detector.cv2.putText", wraps=cv2.putText) as text:
            rendered = render_frame(self.frame, self.configuration)
        self.assertTrue(any(call.args[1] == STATUS for call in text.call_args_list))
        self.assertEqual(rendered.shape, (150, 850, 3))
        self.assertGreater(np.count_nonzero(rendered), 0)
        self.assertEqual(np.count_nonzero(self.frame), 0)

    def test_video_finishes_at_declared_end_and_releases_capture(self):
        capture = FakeCapture([(True, self.frame), (True, self.frame)])
        with FrameSource(self.video, capture_factory=lambda _: capture) as source:
            self.assertEqual(source.fps, 25)
            self.assertIs(source.read(), self.frame)
            self.assertIs(source.read(), self.frame)
            self.assertIsNone(source.read())
        self.assertTrue(capture.released)

    def test_video_pause_does_not_consume_frames(self):
        save_configuration(self.config_path, self.configuration)
        capture = FakeCapture([(True, self.frame), (True, self.frame)])
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch.object(capture, "read", wraps=capture.read) as read, \
                patch("raspberry.src.visor_detector.cv2.namedWindow"), \
                patch("raspberry.src.visor_detector.cv2.imshow"), \
                patch("raspberry.src.visor_detector.cv2.getWindowProperty", return_value=1), \
                patch("raspberry.src.visor_detector.cv2.waitKey", side_effect=[32, -1, ord("q")]), \
                patch("raspberry.src.visor_detector.cv2.destroyAllWindows"):
            run_viewer(self.video, self.config_path)
        self.assertEqual(read.call_count, 1)
        self.assertTrue(capture.released)

    def test_viewer_releases_camera_on_resolution_mismatch(self):
        save_configuration(self.config_path, self.configuration)
        capture = FakeCapture([(True, np.zeros((40, 60, 3), np.uint8))])
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("raspberry.src.visor_detector.cv2.namedWindow"), \
                patch("raspberry.src.visor_detector.cv2.destroyAllWindows"), \
                self.assertRaisesRegex(DetectorError, "resolución"):
            run_viewer(0, self.config_path)
        self.assertTrue(capture.released)

    def test_early_video_read_failure_is_error_not_normal_end(self):
        capture = FakeCapture([(True, self.frame)])
        with self.assertRaisesRegex(DetectorError, "interrumpida"):
            with FrameSource(self.video, capture_factory=lambda _: capture) as source:
                source.read()
                source.read()
        self.assertTrue(capture.released)

    def test_camera_read_failure_is_error_and_releases_capture(self):
        capture = FakeCapture()
        with self.assertRaises(DetectorError):
            with FrameSource(0, capture_factory=lambda _: capture) as source:
                source.read()
        self.assertTrue(capture.released)

    def test_open_failure_and_invalid_metadata_release_capture(self):
        for capture in (
            FakeCapture(opened=False),
            FakeCapture(count=0),
            FakeCapture(fps=float("nan")),
        ):
            with self.subTest(capture=capture), self.assertRaises(DetectorError):
                with FrameSource(self.video, capture_factory=lambda _: capture):
                    self.fail("No debe abrir una fuente inválida")
            self.assertTrue(capture.released)

    def test_local_file_required_without_network_capture(self):
        with patch("raspberry.src.video_source.cv2.VideoCapture") as capture:
            with self.assertRaises(DetectorError):
                FrameSource(self.directory / "missing.avi")
        capture.assert_not_called()

    def test_viewer_uses_existing_configuration_and_releases_on_quit(self):
        save_configuration(self.config_path, self.configuration)
        capture = FakeCapture([(True, self.frame)])
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("raspberry.src.visor_detector.cv2.namedWindow"), \
                patch("raspberry.src.visor_detector.cv2.imshow"), \
                patch("raspberry.src.visor_detector.cv2.waitKey", return_value=ord("q")), \
                patch("raspberry.src.visor_detector.cv2.destroyAllWindows") as close:
            run_viewer(self.video, self.config_path)
        self.assertTrue(capture.released)
        close.assert_called_once()

    def test_selection_saves_real_image_coordinates(self):
        capture = FakeCapture([(True, self.frame)])
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("raspberry.src.visor_detector.cv2.namedWindow"), \
                patch("raspberry.src.visor_detector.cv2.selectROI", return_value=(10, 10, 40, 30)), \
                patch("raspberry.src.visor_detector.cv2.imshow"), \
                patch("raspberry.src.visor_detector.cv2.waitKey", return_value=ord("q")), \
                patch("raspberry.src.visor_detector.cv2.destroyAllWindows"):
            run_viewer(0, self.config_path, select_roi=True)
        self.assertEqual(load_configuration(self.config_path), self.configuration)
        self.assertTrue(capture.released)

    def test_cancel_selection_does_not_replace_configuration(self):
        save_configuration(self.config_path, self.configuration)
        original = self.config_path.read_bytes()
        capture = FakeCapture([(True, self.frame)])
        with patch("raspberry.src.video_source.cv2.VideoCapture", return_value=capture), \
                patch("raspberry.src.visor_detector.cv2.namedWindow"), \
                patch("raspberry.src.visor_detector.cv2.selectROI", return_value=(0, 0, 0, 0)), \
                patch("raspberry.src.visor_detector.cv2.destroyAllWindows"):
            run_viewer(0, self.config_path, select_roi=True)
        self.assertEqual(self.config_path.read_bytes(), original)
        self.assertTrue(capture.released)

    def test_real_synthetic_video_decodes_and_reaches_end(self):
        writer = cv2.VideoWriter(
            str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 80)
        )
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(3):
                writer.write(self.frame)
        finally:
            writer.release()
        with FrameSource(self.video) as source:
            for _ in range(3):
                self.assertEqual(source.read().shape, self.frame.shape)
            self.assertIsNone(source.read())


if __name__ == "__main__":
    unittest.main()
