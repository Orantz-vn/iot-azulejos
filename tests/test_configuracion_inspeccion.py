import copy
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from raspberry.src.configuracion_inspeccion import load_inspection_configuration
from raspberry.src.detector import DetectorError
from raspberry.src.iniciar_inspeccion import main


class InspectionConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "inspection.json"
        self.roi_path = self.directory / "roi.json"
        self.roi_path.write_text(json.dumps({
            "frame_width": 120,
            "frame_height": 80,
            "roi": {"x": 10, "y": 10, "width": 40, "height": 30},
        }), encoding="utf-8")
        self.value = {
            "version": 1,
            "source": {"kind": "camera", "index": 0},
            "roi_config": "roi.json",
            "episodes": {
                "defect_predictions": 3,
                "good_predictions": 3,
                "minimum_confidence": 0.8,
            },
        }

    def write(self, value=None):
        self.path.write_text(
            json.dumps(self.value if value is None else value), encoding="utf-8"
        )

    def test_loads_camera_and_existing_roi_format(self):
        self.write()
        configuration = load_inspection_configuration(self.path)
        self.assertEqual(configuration.source, 0)
        self.assertEqual(configuration.roi_path, self.roi_path.resolve())
        self.assertEqual(configuration.view.roi.width, 40)
        self.assertEqual(configuration.view.frame_width, 120)
        self.assertEqual(configuration.episodes.defect_predictions, 3)

    def test_resolves_video_and_roi_relative_to_configuration_not_cwd(self):
        video = self.directory / "video.avi"
        video.touch()
        self.value["source"] = {"kind": "video", "path": "video.avi"}
        self.write()
        configuration = load_inspection_configuration(self.path)
        self.assertEqual(configuration.source, video.resolve())
        self.assertEqual(configuration.roi_path, self.roi_path.resolve())

    def test_absolute_paths_are_supported(self):
        self.value["roi_config"] = str(self.roi_path)
        self.write()
        self.assertEqual(load_inspection_configuration(self.path).roi_path, self.roi_path)

    def test_rejects_missing_unknown_or_unsupported_fields(self):
        cases = []
        for field in self.value:
            missing = copy.deepcopy(self.value)
            del missing[field]
            cases.append(missing)
        for version in (True, 1.0, 0, 2, "1"):
            cases.append({**self.value, "version": version})
        cases.extend([[], None, {**self.value, "token": "not-allowed"}])
        for value in cases:
            with self.subTest(value=value):
                self.path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(DetectorError):
                    load_inspection_configuration(self.path)

    def test_rejects_invalid_source(self):
        for source in (
            {}, None, {"kind": "network", "path": "https://example.invalid/video"},
            {"kind": "camera", "index": True},
            {"kind": "camera", "index": -1},
            {"kind": "camera", "index": "0"},
            {"kind": "camera", "index": 0, "path": "extra"},
            {"kind": "video", "path": ""},
            {"kind": "video", "path": 10},
            {"kind": "video", "path": "missing.avi"},
        ):
            with self.subTest(source=source):
                self.write({**self.value, "source": source})
                with self.assertRaises(DetectorError):
                    load_inspection_configuration(self.path)

    def test_rejects_invalid_episode_parameters(self):
        for episodes in (
            {}, [], {**self.value["episodes"], "extra": 1},
            {**self.value["episodes"], "defect_predictions": True},
            {**self.value["episodes"], "good_predictions": 0},
            {**self.value["episodes"], "minimum_confidence": 1.1},
        ):
            with self.subTest(episodes=episodes):
                self.write({**self.value, "episodes": episodes})
                with self.assertRaises(DetectorError):
                    load_inspection_configuration(self.path)

    def test_custom_episode_parameters(self):
        self.value["episodes"] = {
            "defect_predictions": 5, "good_predictions": 2, "minimum_confidence": 0.95
        }
        self.write()
        configuration = load_inspection_configuration(self.path)
        self.assertEqual(configuration.episodes.defect_predictions, 5)
        self.assertEqual(configuration.episodes.good_predictions, 2)
        self.assertEqual(configuration.episodes.minimum_confidence, 0.95)

    def test_rejects_missing_or_invalid_roi_file(self):
        for path in ("missing.json", "", None):
            with self.subTest(path=path):
                self.write({**self.value, "roi_config": path})
                with self.assertRaises(DetectorError):
                    load_inspection_configuration(self.path)
        self.write()
        self.roi_path.write_text("{}", encoding="utf-8")
        with self.assertRaises(DetectorError):
            load_inspection_configuration(self.path)

    def test_rejects_bad_json_duplicates_and_nonfinite_constants(self):
        for text in (
            "{", '{"version": 1, "version": 1}',
            '{"value": NaN}', '{"value": Infinity}',
        ):
            with self.subTest(text=text):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaises(DetectorError):
                    load_inspection_configuration(self.path)
        self.path.write_bytes(b"\xff")
        with self.assertRaises(DetectorError):
            load_inspection_configuration(self.path)

    def test_check_does_not_open_capture_or_create_output_files(self):
        self.write()
        before = set(self.directory.iterdir())
        output = StringIO()
        with patch("raspberry.src.video_source.cv2.VideoCapture") as capture, \
                patch("raspberry.src.visor_detector.cv2.namedWindow") as window, \
                redirect_stdout(output):
            code = main(["--config", str(self.path), "--check"])
        self.assertEqual(code, 0)
        self.assertIn("no valida", output.getvalue())
        capture.assert_not_called()
        window.assert_not_called()
        self.assertEqual(set(self.directory.iterdir()), before)

    def test_run_reports_no_model_without_opening_source(self):
        self.write()
        error = StringIO()
        with patch("raspberry.src.video_source.cv2.VideoCapture") as capture, \
                redirect_stderr(error):
            code = main(["--config", str(self.path), "--run"])
        self.assertEqual(code, 1)
        self.assertIn("Modelo no disponible", error.getvalue())
        capture.assert_not_called()

    def test_invalid_configuration_returns_failure(self):
        self.path.write_text("{}", encoding="utf-8")
        with redirect_stderr(StringIO()):
            self.assertEqual(main(["--config", str(self.path), "--check"]), 1)

    def test_missing_common_configuration_returns_failure(self):
        with redirect_stderr(StringIO()):
            self.assertEqual(main(["--config", str(self.path), "--check"]), 1)

    def test_template_works_with_separately_selected_roi(self):
        template = Path(__file__).resolve().parent.parent / "inspeccion.example.json"
        self.path.write_bytes(template.read_bytes())
        self.roi_path.rename(self.directory / "roi-camera.json")
        configuration = load_inspection_configuration(self.path)
        self.assertEqual(configuration.source, 0)
        self.assertEqual(configuration.episodes.good_predictions, 3)

    def test_cli_requires_exactly_one_mode(self):
        for options in ([], ["--check", "--run"]):
            with self.subTest(options=options), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main(["--config", str(self.path), *options])
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
