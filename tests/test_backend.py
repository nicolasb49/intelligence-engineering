"""Checks for app/backend.py with the real model: python -m unittest tests.test_backend"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import backend
from src.detector import config as cfg

IMAGES = cfg.ROOT / "data/raw/daimler/images"
# The main model is not in the repository. Any checkpoint will do for these tests.
WEIGHTS = next((path for path in (cfg.ROOT / "models/adas-detector.pt", cfg.ROOT / "models/yolov8n-coco.pt")
                if path.exists()), None)


@unittest.skipUnless(WEIGHTS and IMAGES.exists(), "model weights or Daimler images are missing")
class Backend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, {"ADAS_MODEL_WEIGHTS": str(WEIGHTS)}))
        # Return status 500 like the real server instead of raising the error in the test.
        cls.client = cls.enterClassContext(TestClient(backend.app, raise_server_exceptions=False))
        cls.image = sorted(IMAGES.glob("*.jpg"))[60].read_bytes()

    def setUp(self):
        # Empty database for every test, the real one is not touched.
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"ADAS_MONITORING_DB": str(Path(folder) / "requests.db")}))

    def predict(self, data, **params):
        return self.client.post("/predict", files={"file": ("upload", data)}, params=params)

    def test_health_names_the_model(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "model": WEIGHTS.stem})

    def test_prediction_has_all_fields(self):
        response = self.predict(self.image, conf=.01)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(set(result), {"model", "image", "inference_ms", "detections", "api_ms"})
        self.assertGreaterEqual(result["api_ms"], result["inference_ms"])
        self.assertTrue(result["detections"])
        for found in result["detections"]:
            self.assertEqual(set(found), {"class_id", "class_name", "confidence", "box"})
            self.assertEqual(set(found["box"]), {"x1", "y1", "x2", "y2"})

    def test_conf_filters_detections(self):
        scores = [found["confidence"] for found in self.predict(self.image, conf=.01).json()["detections"]]
        strict = self.predict(self.image, conf=.5).json()["detections"]
        self.assertEqual(len(strict), sum(score > .5 for score in scores))
        self.assertEqual(self.predict(self.image, conf=2).status_code, 422)

    def test_unusable_uploads_are_client_errors(self):
        response = self.predict(b"this is a text file")
        self.assertEqual(response.status_code, 400)
        self.assertIn("Not a readable image", response.json()["detail"])
        with patch.object(backend, "MAX_UPLOAD_BYTES", 100):
            self.assertEqual(self.predict(self.image).status_code, 413)

    def test_server_survives_an_unexpected_error(self):
        with patch.object(self.client.app.state.detector, "predict", side_effect=RuntimeError):
            self.assertEqual(self.predict(self.image).status_code, 500)
        self.assertEqual(self.predict(self.image).status_code, 200)

    def test_monitoring_without_requests(self):
        summary = self.client.get("/monitoring").json()
        self.assertEqual(summary["requests"], {"total": 0, "successful": 0, "failed": 0})
        self.assertIsNone(summary["mean_inference_ms"])
        self.assertEqual(summary["classes"], {})

    def test_monitoring_counts_valid_and_invalid_requests(self):
        result = self.predict(self.image, conf=.01).json()
        self.predict(b"this is a text file")
        summary = self.client.get("/monitoring", params={"recent": 50}).json()
        self.assertEqual(summary["requests"], {"total": 2, "successful": 1, "failed": 1})
        self.assertEqual(summary["processed_images"], 1)
        # The failed request must not change the means.
        self.assertEqual(summary["mean_inference_ms"], result["inference_ms"])
        self.assertEqual(summary["mean_api_ms"], result["api_ms"])
        scores = [found["confidence"] for found in result["detections"]]
        self.assertEqual(summary["detected_objects"], len(scores))
        self.assertAlmostEqual(summary["mean_confidence"], sum(scores) / len(scores), places=3)
        self.assertEqual(sum(c["count"] for c in summary["classes"].values()), len(scores))
        self.assertEqual([entry["status"] for entry in summary["recent"]], [200, 400])

    def test_unexpected_error_is_recorded(self):
        with patch.object(self.client.app.state.detector, "predict", side_effect=RuntimeError):
            self.predict(self.image)
        recent = self.client.get("/monitoring", params={"recent": 1}).json()["recent"]
        self.assertEqual(recent[0]["status"], 500)


class Startup(unittest.TestCase):
    def test_missing_weights_stop_the_start(self):
        with patch.dict(os.environ, {"ADAS_MODEL_WEIGHTS": "models/missing.pt"}):
            with self.assertRaisesRegex(FileNotFoundError, "models/missing.pt is missing"):
                with TestClient(backend.app):
                    pass


if __name__ == "__main__":
    unittest.main()
