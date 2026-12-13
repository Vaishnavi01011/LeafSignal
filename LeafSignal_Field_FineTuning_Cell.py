# Run after the B2 model-loading cell and PlantDoc download.
import copy
import random
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

torch.manual_seed(42)
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
model.to(device).eval()

mapping = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Apple leaf": "Apple___healthy",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot"
}

# Read and resize once; exclude exact/near duplicates before splitting.
def fingerprint(image):
    pixels = list(image.convert("L").resize((9, 8)).getdata())
    return sum(int(pixels[r*9+c] > pixels[r*9+c+1]) << (r*8+c)
               for r in range(8) for c in range(8))

def load_rows(folder, seen):
    rows = []
    for source, target in tqdm(mapping.items(), desc=folder.name):
        for p in sorted((folder / source).glob("*")):
            if not p.is_file():
                continue
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                key = fingerprint(im)
                if any((key ^ other).bit_count() <= 2 for other in seen):
                    continue
                seen.add(key)
                rows.append((im.resize((224, 224), Image.Resampling.BILINEAR),
                             labels.index(target)))
            except (OSError, ValueError):
                continue
    return rows

seen = set()
test_rows = load_rows(PLANTDOC_PATH / "test", seen)
field_rows = load_rows(PLANTDOC_PATH / "train", seen)
train_rows, val_rows = train_test_split(
    field_rows, test_size=0.2, random_state=42,
    stratify=[y for _, y in field_rows]
)
print("Field training:", len(train_rows), "Validation:", len(val_rows), "Test:", len(test_rows))

# Small PlantVillage replay, if the original local dataset is still available.
rng = random.Random(42)
replay_count = 0
for root in [Path("/content/PlantVillage_color"), Path("/content/PlantVillage-Dataset/raw/color")]:
    if all((root / label).is_dir() for label in labels):
        for label in labels:
            photos = [p for p in (root / label).iterdir() if p.is_file()]
            for p in rng.sample(photos, min(10, len(photos))):
                try:
                    with Image.open(p) as im:
                        im = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                    train_rows.append((im, labels.index(label)))
                    replay_count += 1
                except (OSError, ValueError):
                    continue
        break
print("PlantVillage replay images:", replay_count)

class LeafRows(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        im, y = self.rows[i]
        return transform(im), y

# Cache the frozen feature blocks once to make CPU training practical.
backbone = model.features[:-1].eval()
def cache(rows, name):
    x, y = [], []
    with torch.no_grad():
        for images_batch, targets in tqdm(DataLoader(LeafRows(rows), batch_size=32, num_workers=0), desc=name):
            x.append(backbone(images_batch.to(device)).cpu())
            y.append(targets)
    return torch.cat(x), torch.cat(y)

train_x, train_y = cache(train_rows, "Training features")
val_x, val_y = cache(val_rows, "Validation features")
test_x, test_y = cache(test_rows, "Test features")

def head(features):
    return model.classifier(torch.flatten(model.avgpool(model.features[-1](features)), 1))

def evaluate(x, y):
    model.eval()
    predicted = []
    with torch.no_grad():
        for batch in x.split(32):
            predicted.extend(head(batch.to(device)).argmax(1).cpu().tolist())
    actual = y.tolist()
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=sorted(set(actual)),
                             average="macro", zero_division=0)
    }

before = evaluate(val_x, val_y)
before_test = evaluate(test_x, test_y)
print("Before fine-tuning:", before)

for p in model.parameters():
    p.requires_grad = False
for p in model.features[-1].parameters():
    p.requires_grad = True
for p in model.classifier.parameters():
    p.requires_grad = True

optimizer = torch.optim.Adam([
    {"params": model.features[-1].parameters(), "lr": 0.0001},
    {"params": model.classifier.parameters(), "lr": 0.0005}
])
criterion = torch.nn.CrossEntropyLoss()
loader = DataLoader(TensorDataset(train_x, train_y), batch_size=32, shuffle=True)
best_f1 = before["macro_f1"]
best_state = copy.deepcopy(model.state_dict())
improved = False
history = []

for epoch in range(2):
    model.features[-1].train()
    model.classifier.train()
    for batch, targets in tqdm(loader, desc=f"Epoch {epoch+1}/2"):
        optimizer.zero_grad()
        loss = criterion(head(batch.to(device)), targets.to(device))
        loss.backward()
        optimizer.step()
    result = evaluate(val_x, val_y)
    history.append(result)
    print("Epoch", epoch+1, result)
    if result["macro_f1"] > best_f1:
        best_f1 = result["macro_f1"]
        best_state = copy.deepcopy(model.state_dict())
        improved = True

model.load_state_dict(best_state)
model.eval()
after = evaluate(val_x, val_y)
after_test = evaluate(test_x, test_y)
print("Validation before:", before, "After:", after)
print("Held-out PlantDoc test before:", before_test, "After:", after_test)

if improved:
    path = Path("/content/best_mobilenet_field.pth")
    torch.save(model.cpu().state_dict(), path)
    results = {"validation_before": before, "validation_after": after,
               "test_before": before_test, "test_after": after_test,
               "replay_images": replay_count, "field_train_count": len(field_rows)-len(val_rows),
               "validation_count": len(val_rows), "test_count": len(test_rows),
               "mapping": mapping, "history": history,
               "selection": "Validation macro-F1; held-out test not used for checkpoint selection"}
    archive_path = "/content/LeafSignal_Field_FineTuned.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path, path.name)
        z.writestr("field_finetuning_results.json", json.dumps(results, indent=2))
        z.writestr("labels.json", json.dumps(labels, indent=2))
    print("Validation improved; field-trained candidate saved. Original checkpoint unchanged.")
    files.download(archive_path)
else:
    print("No validation improvement. Original model retained.")
    model.cpu()
