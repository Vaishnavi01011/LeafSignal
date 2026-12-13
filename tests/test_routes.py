"""Flask route contract tests using an injected stub (not actual model evaluation)."""
import unittest
from pathlib import Path
from io import BytesIO
import sys
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app

class Stub:
    def predict(self, image):
        return {"prediction":"Apple___healthy","confidence":0.7,
                "top3":[{"label":"Apple___healthy","probability":0.7}],
                "probabilities":{"Apple___healthy":0.7},"cpu_ms":1.0}

def png():
    buffer = BytesIO()
    Image.new("RGB", (12, 12), "green").save(buffer, "PNG")
    buffer.seek(0)
    return buffer

class Routes(unittest.TestCase):
    def setUp(self):
        self.client = create_app(predictor=Stub()).test_client()
    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)
    def test_invalid(self):
        result = self.client.post("/api/predict", data={"image":(BytesIO(b"hello"), "bad.txt")})
        self.assertEqual(result.status_code, 400)
        self.assertIn("error", result.get_json())
    def test_result(self):
        result = self.client.post("/predict", data={"image":(png(), "sample.png")})
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"70.00", result.data)
    def test_api(self):
        result = self.client.post("/api/predict", data={"image":(png(), "sample.png")})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.get_json()["prediction"], "Apple___healthy")
    def test_missing_checkpoint(self):
        client = create_app(artifact_dir=Path("/nonexistent-leafsignal-artifacts")).test_client()
        response = client.post("/api/predict", data={"image":(png(), "sample.png")})
        self.assertEqual(response.status_code, 503)
        self.assertIn("missing", response.get_json()["error"].lower())

if __name__ == "__main__":
    unittest.main()
