# LeafSignal — Plant disease screening

A Flask application using MobileNetV3 Small, initially trained on PlantVillage and then adapted using PlantDoc. Upload a JPG or PNG leaf image to view the highest-probability class, model confidence, three leading predictions and CPU inference time.

**Research prototype only.** The model may misidentify the crop or disease, even at high confidence. It is not a confirmed disease diagnosis.

## Model

The deployed field-adapted v2 checkpoint has 38 output classes. PlantDoc adaptation used 25 mapped classes. The held-out PlantDoc test accuracy improved from 13.95% to 43.26% and macro-F1 from 13.16% to 43.18% on the same 215-image test set. The final model was selected by validation macro-F1. Performance on PlantVillage after field adaptation was not re-evaluated.

- `artifacts/best_mobilenet_field_v2.pth`: verified model weights
- `artifacts/config.json`: architecture, resize and normalization parameters
- `artifacts/labels.json`: ordered output labels
- `app.py`: Flask routes and input validation
- `inference.py`: image preprocessing, CPU inference and softmax
- `templates/` and `static/`: browser interface
- `scripts/verify_deployment.py`: deployment test runner
- `Milestone_02_and_03_LeafSignal_Clean.ipynb`: model development and export notebook

Browser → Flask route → inference module → MobileNetV3 Small → class probabilities → browser.

## Run locally on Windows

Install Python 3.12.10 and open Command Prompt in this project folder. Run the first three commands only once to create the environment and install dependencies.

```cmd
"%LocalAppData%\Programs\Python\Python312\python.exe" -m venv "%LocalAppData%\LeafSignal_venv"
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" -m pip install -r requirements.txt
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" app.py
```

Open http://127.0.0.1:5000. Keep the server running. This Flask development server is for local testing, not production.

## Model export and verification

Run only B3 in the cleaned notebook to export the saved v2 checkpoint and notebook reference probabilities. Do not retrain or substitute a different checkpoint. Select the same three source images used in the reference check if reproducing these exact results. Extract the resulting ZIP into the project folder. With the Flask server running, open a second CMD in the same folder.

```cmd
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" scripts\verify_deployment.py
```

The script writes CSV and JSON evidence under `evidence/`.

## Recorded deployment test (13 December 2026)

| Input | Notebook / application top prediction | Notebook / application probability |
|---|---|---|
| Corn | Common rust | 0.984 / 0.984 |
| Grape | Black rot | 0.966 / 0.966 |
| Potato | Early blight | 0.944 / 0.944 |

All 38 probabilities matched to three decimal places in each case. All three exact image-byte hashes matched. The potato source describes late blight; parity is agreement, not accuracy.

Three further external images: apple scab → potato late blight (56.60%); squash powdery mildew → raspberry healthy (32.19%); tomato leaf → tomato bacterial spot (43.45%; disease label unknown). Two incorrect results, one unverified. The documented capture dates are later than the original source datasets; dataset membership was not checked by a separate exhaustive byte comparison.

Invalid TXT file: HTTP 400, with a readable error message.
Laptop CPU: 149.44 ms for one warmed prediction (preprocessing, forward pass, softmax; excludes upload, decoding and startup). Windows 11, Python 3.12.10, PyTorch 2.15.0+cpu.

See [model provenance](MODEL_PROVENANCE.md), [image sources/credits](evidence/UNSEEN_PROVENANCE.md) and the generated evidence. The original PlantVillage-only deployment is separate and must not be confused with this checkpoint.

## Data sources

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)
- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)

Third-party images retain their source licenses as listed in the evidence credits. Dataset collections are not included in this repository.
