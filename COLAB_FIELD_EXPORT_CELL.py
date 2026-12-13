# Load the exported model and make three notebook-side reference predictions.
import hashlib, io, json, zipfile
from pathlib import Path
from google.colab import files
from PIL import Image
import torch
from torchvision import models, transforms

labels = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
config = {'architecture': 'mobilenet_v3_small', 'num_classes': 38, 'image_size': [224, 224], 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225], 'resize_interpolation': 'bilinear', 'color_mode': 'RGB', 'checkpoint': 'best_mobilenet_field_v2.pth'}
expected_hash = "a799db5cd2b1ade6ac5c18e798919cb72ac44bb750bf956a78a8e0b999ab554c"
checkpoint = Path("/content/best_mobilenet_field_v2.pth")

# Reuse the correct checkpoint if it is already in Colab.
weights = checkpoint.read_bytes() if checkpoint.is_file() else b""
if hashlib.sha256(weights).hexdigest() != expected_hash:
    print("Upload best_mobilenet_field_v2.pth or LeafSignal_Field_Deployment.zip.")
    uploaded = files.upload()
    for name, content in uploaded.items():
        if name.lower().endswith(".pth"):
            candidate = content
        elif zipfile.is_zipfile(io.BytesIO(content)):
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                member = next((n for n in archive.namelist()
                               if n.rsplit("/", 1)[-1] == config["checkpoint"]), None)
                candidate = archive.read(member) if member else b""
        else:
            continue
        if hashlib.sha256(candidate).hexdigest() == expected_hash:
            weights = candidate
            break
    if hashlib.sha256(weights).hexdigest() != expected_hash:
        raise ValueError("Please upload the exact fine-tuned checkpoint ZIP and rerun this cell.")
    checkpoint.write_bytes(weights)

model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(labels))
model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize(tuple(config["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize(config["mean"], config["std"])
])

# Use local images if the dataset is still available; otherwise upload three.
images = []
for folder in [Path("/content/PlantVillage_color"), Path("/content/PlantVillage-Dataset/raw/color")]:
    if all((folder / label).is_dir() for label in labels):
        for label in labels:
            photo = next((p for p in sorted((folder / label).iterdir())
                          if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
            if photo:
                images.append((photo.name, photo.read_bytes()))
            if len(images) == 3:
                break
        if len(images) == 3:
            break
        images = []
if len(images) != 3:
    print("Upload three different leaf photos (JPG or PNG).")
    images = [(name, content) for name, content in files.upload().items()
              if Path(name).suffix.lower() in (".jpg", ".jpeg", ".png")]
if len(images) != 3 or len({hashlib.sha256(raw).hexdigest() for _, raw in images}) != 3:
    raise ValueError("Choose exactly three different JPEG or PNG photos.")

samples = []
output = "/content/LeafSignal_Field_Parity_Evidence.zip"
with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("artifacts/" + config["checkpoint"], weights)
    archive.writestr("artifacts/labels.json", json.dumps(labels, indent=2))
    archive.writestr("artifacts/config.json", json.dumps(config, indent=2))

    for index, (name, raw) in enumerate(images, 1):
        # Some downloaded files have a .jpg name but a different actual format.
        # Decode first, and convert to real JPEG if needed. The exported bytes
        # are exactly the bytes used for the notebook prediction.
        with Image.open(io.BytesIO(raw)) as image:
            suffix = ".png" if image.format == "PNG" else ".jpg"
            if (image.format not in ("JPEG", "PNG") or
                    len(raw) > 8 * 1024 * 1024 or image.width * image.height > 24_000_000):
                rgb = image.convert("RGB")
                rgb.thumbnail((1600, 1600))
                buffer = io.BytesIO()
                rgb.save(buffer, format="JPEG", quality=92)
                raw = buffer.getvalue()
                suffix = ".jpg"
                print(f"{name}: converted to a valid JPEG for parity testing.")
        with Image.open(io.BytesIO(raw)) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0].tolist()
        predicted = max(range(len(labels)), key=probabilities.__getitem__)
        filename = f"parity_{index}{suffix}"
        archive.writestr("evidence/parity_images/" + filename, raw)
        samples.append({
            "filename": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "prediction": labels[predicted],
            "confidence": probabilities[predicted],
            "probabilities": dict(zip(labels, probabilities))
        })
        print(f"{filename}: {labels[predicted]} ({probabilities[predicted]:.3f})")

    archive.writestr("evidence/notebook_reference.json", json.dumps({
        "checkpoint_sha256": expected_hash, "samples": samples
    }, indent=2))

print("Export completed. Download the ZIP for Flask testing.")
files.download(output)
