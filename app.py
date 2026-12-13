"""Flask interface: HTML and JSON routes share the same inference path."""
from flask import Flask, render_template, request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from pathlib import Path
from io import BytesIO
import base64
import hashlib
from threading import Lock
from inference import ARTIFACTS, MAX_BYTES, Predictor, InputError, ModelUnavailable, decode_image

NOTICE = ("Research prototype for screening leaf images in 38 PlantVillage classes. "
          "A model probability is not a confirmed disease diagnosis; performance on field images may be much lower.")

def display_label(label):
    crop, _, disease = label.partition("___")
    return crop.replace("_", " ").strip() + " / " + disease.replace("_", " ").strip()

def create_app(predictor=None, artifact_dir=ARTIFACTS):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 128 * 1024
    app.jinja_env.filters["display_label"] = display_label
    artifact_dir = Path(artifact_dir)
    active_predictor = predictor
    load_lock = Lock()
    model_path = artifact_dir / "best_mobilenet_field_v2.pth"

    def get_predictor():
        nonlocal active_predictor
        with load_lock:
            if active_predictor is None:
                if not model_path.is_file():
                    raise ModelUnavailable("Trained weights are missing. Export the checkpoint from Colab and place it in the artifacts folder.")
                try:
                    active_predictor = Predictor(artifact_dir)
                except Exception as error:
                    app.logger.exception("Unable to load trained model")
                    raise ModelUnavailable("The model could not load. Check the checkpoint, labels, configuration and CPU dependencies.") from error
        return active_predictor

    def render(result=None, error=None, preview=None, name=None, status=200):
        return render_template("index.html", result=result, error=error, preview=preview,
                               name=name, model_present=model_path.is_file() or predictor is not None,
                               notice=NOTICE), status

    def analyse():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            raise InputError("Choose a leaf image to analyse.")
        data = upload.stream.read(MAX_BYTES + 1)
        image = decode_image(data, upload.filename)
        result = get_predictor().predict(image)
        result.update({"filename": upload.filename, "sha256": hashlib.sha256(data).hexdigest(), "notice": NOTICE})
        thumbnail = image.copy()
        thumbnail.thumbnail((850, 850))
        buffer = BytesIO()
        thumbnail.save(buffer, format="JPEG", quality=88)
        return result, "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    @app.get("/")
    def home():
        return render()

    @app.post("/predict")
    def predict_page():
        try:
            result, preview = analyse()
            return render(result=result, preview=preview, name=result["filename"])
        except InputError as error:
            return render(error=str(error), status=400)
        except ModelUnavailable as error:
            return render(error=str(error), status=503)

    @app.post("/api/predict")
    def predict_api():
        try:
            result, _ = analyse()
            return jsonify(result)
        except InputError as error:
            return jsonify(error=str(error)), 400
        except ModelUnavailable as error:
            return jsonify(error=str(error)), 503

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        message = "The image exceeds the 8 MB upload limit."
        if request.path.startswith("/api/"):
            return jsonify(error=message), 413
        return render(error=message, status=413)

    return app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
