"""CPU inference for the MobileNetV3 Small checkpoint exported from Milestone 02."""
from pathlib import Path
import json
import time
import warnings
from io import BytesIO
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000

class InputError(ValueError):
    pass

class ModelUnavailable(RuntimeError):
    pass

def decode_image(data, filename):
    if not data:
        raise InputError("Choose a non-empty leaf image first.")
    if len(data) > MAX_BYTES:
        raise InputError("The image exceeds the 8 MB upload limit.")
    if Path(filename or "").suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise InputError("Unsupported file type. Choose a JPG, JPEG or PNG image.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise InputError("The file contents are not JPEG or PNG.")
                if image.width * image.height > MAX_PIXELS:
                    raise InputError("The image is too large. Use a smaller photo.")
                image.load()
                return image.convert("RGB")
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InputError("The file could not be read as a valid image.") from exc

class Predictor:
    def __init__(self, artifacts=ARTIFACTS):
        import torch
        from torchvision import models, transforms
        from torchvision.transforms import InterpolationMode
        self.torch = torch
        artifacts = Path(artifacts)
        self.config = json.loads((artifacts / "config.json").read_text())
        self.labels = json.loads((artifacts / "labels.json").read_text())
        c = self.config
        if c["architecture"] != "mobilenet_v3_small" or len(self.labels) != c["num_classes"] or len(set(self.labels)) != len(self.labels):
            raise ValueError("Invalid model configuration or label order.")
        if c["image_size"] != [224, 224] or c["resize_interpolation"] != "bilinear" or c["color_mode"] != "RGB":
            raise ValueError("Unexpected preprocessing configuration.")
        self.model = models.mobilenet_v3_small(weights=None)
        self.model.classifier[3] = torch.nn.Linear(self.model.classifier[3].in_features, len(self.labels))
        state = torch.load(artifacts / c["checkpoint"], map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to("cpu").eval()
        self.transform = transforms.Compose([
            transforms.Resize(tuple(c["image_size"]), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(c["mean"], c["std"]),
        ])

    def predict(self, image):
        """Time preprocessing + forward pass + softmax, excluding loading/upload."""
        start = time.perf_counter()
        with self.torch.inference_mode():
            logits = self.model(self.transform(image).unsqueeze(0))
            probs = self.torch.softmax(logits, dim=1)[0].tolist()
        elapsed = (time.perf_counter() - start) * 1000
        indices = sorted(range(len(probs)), key=lambda index: probs[index], reverse=True)
        top = indices[0]
        return {
            "prediction": self.labels[top],
            "confidence": probs[top],
            "top3": [{"label": self.labels[i], "probability": probs[i]} for i in indices[:3]],
            "probabilities": dict(zip(self.labels, probs)),
            "cpu_ms": elapsed,
        }
