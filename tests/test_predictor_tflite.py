import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from raspberry.src.detector import DetectorError, Prediction
from raspberry.src.predictor_tflite import LiteRTPredictor


class FakeInterpreter:
    def __init__(self, _model_path=None, output=(0.2, 0.8)):
        self.output = np.asarray([output], dtype=np.float32)
        self.input = None

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return [{"shape": np.array([1, 224, 224, 3]), "dtype": np.float32, "index": 3}]

    def get_output_details(self):
        return [{"shape": np.array([1, 2]), "dtype": np.float32, "index": 7}]

    def set_tensor(self, index, value):
        self.input = (index, value)

    def invoke(self):
        pass

    def get_tensor(self, index):
        return self.output


class LiteRTPredictorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.model = self.folder / "clasificador_azulejos.tflite"
        self.model.write_bytes(b"synthetic model")
        self.contract = self.folder / "contrato.json"
        self.write_contract()
        self.interpreter = FakeInterpreter()

    def write_contract(self, sha256=None):
        self.contract.write_text(json.dumps({
            "version": 1,
            "estado": "DEMO_NO_VALIDADO",
            "modelo": "clasificador_azulejos.tflite",
            "sha256": sha256 or hashlib.sha256(self.model.read_bytes()).hexdigest(),
            "entrada": {
                "forma": [1, 224, 224, 3],
                "tipo": "float32",
                "canales": "RGB",
                "rango": [0.0, 255.0],
                "normalizacion": "incluida en el modelo (MobileNetV3 include_preprocessing)",
                "preprocesado": (
                    "ROI que encuadre un único azulejo con ~5% de margen; letterbox a "
                    "224x224 conservando proporción, centrado, relleno RGB [114, 114, 114]"
                ),
            },
            "salida": {
                "forma": [1, 2],
                "tipo": "float32",
                "clases": ["bueno", "defectuoso"],
                "activacion": "softmax",
            },
        }), encoding="utf-8")

    def create_predictor(self):
        return LiteRTPredictor(
            self.model,
            interpreter_factory=lambda **_kwargs: self.interpreter,
        )

    def test_preprocesses_bgr_as_rgb_float32_letterbox_and_predicts(self):
        image = np.full((2, 4, 3), (10, 20, 30), dtype=np.uint8)

        result = self.create_predictor().predict(image)

        self.assertEqual(result.label, "defectuoso")
        self.assertAlmostEqual(result.confidence, 0.8)
        index, tensor = self.interpreter.input
        self.assertEqual(index, 3)
        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_array_equal(tensor[0, 0, 0], [114, 114, 114])
        np.testing.assert_array_equal(tensor[0, 100, 100], [30, 20, 10])

    def test_rejects_model_when_contract_hash_does_not_match(self):
        self.write_contract("0" * 64)
        factory = Mock()

        with self.assertRaisesRegex(DetectorError, "SHA-256"):
            LiteRTPredictor(self.model, interpreter_factory=factory)

        factory.assert_not_called()

    def test_rejects_non_probability_output(self):
        self.interpreter.output = np.asarray([[0.2, 0.7]], dtype=np.float32)

        with self.assertRaisesRegex(DetectorError, "softmax"):
            self.create_predictor().predict(np.zeros((8, 8, 3), dtype=np.uint8))

    def test_rejects_invalid_image_without_invoking_model(self):
        predictor = self.create_predictor()

        with self.assertRaisesRegex(DetectorError, "BGR uint8"):
            predictor.predict(np.zeros((8, 8), dtype=np.uint8))

        self.assertIsNone(self.interpreter.input)


if __name__ == "__main__":
    unittest.main()
