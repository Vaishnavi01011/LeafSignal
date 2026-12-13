"""Run against the real local Flask app. Produces CSV/JSON evidence; never makes up outputs."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from io import BytesIO
import requests

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
SUPPORTED = {".jpg", ".jpeg", ".png"}

def post(url, path):
    with path.open("rb") as stream:
        response = requests.post(url, files={"image": (path.name, stream)}, timeout=120)
    response.raise_for_status()
    return response.json()

def write_csv(name, rows):
    with (EVIDENCE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5000/api/predict")
    parser.add_argument("--unseen-dir", type=Path, default=EVIDENCE / "unseen")
    args = parser.parse_args()
    EVIDENCE.mkdir(exist_ok=True)
    reference = json.loads((EVIDENCE / "notebook_reference.json").read_text())
    checkpoint = ROOT / "artifacts" / "best_mobilenet_field_v2.pth"
    if reference.get("checkpoint_sha256") != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError("Notebook and application checkpoints differ.")
    entries = reference["samples"]
    if len(entries) != 3:
        raise ValueError("Expected exactly three exported parity samples.")
    rows = []
    details = []
    for sample in entries:
        image = EVIDENCE / "parity_images" / sample["filename"]
        expected = sample["probabilities"]
        output = post(args.url, image)
        actual = output["probabilities"]
        if set(expected) != set(actual) or len(expected) != 38:
            raise ValueError("Notebook and application label sets differ.")
        sha = hashlib.sha256(image.read_bytes()).hexdigest()
        same_hash = sha == sample["sha256"] == output["sha256"]
        difference = max(abs(expected[key] - actual[key]) for key in expected)
        same_prediction = sample["prediction"] == output["prediction"]
        match2 = all(round(expected[key], 2) == round(actual[key], 2) for key in expected)
        match3 = all(round(expected[key], 3) == round(actual[key], 3) for key in expected)
        passed = same_hash and same_prediction and difference <= 0.001 and (match2 or match3)
        row = {"image": image.name, "notebook_prediction": sample["prediction"],
               "app_prediction": output["prediction"], "notebook_probability": f'{sample["confidence"]:.3f}',
               "app_probability": f'{output["confidence"]:.3f}', "max_abs_difference_38": f"{difference:.8g}",
               "all_38_match_2dp": match2, "all_38_match_3dp": match3, "identical_image_sha256": same_hash,
               "pass": passed, "cpu_ms": round(output["cpu_ms"], 3)}
        rows.append(row)
        details.append({"notebook": sample, "application": output})
        print("PARITY:", row)
    write_csv("parity_results.csv", rows)
    (EVIDENCE / "parity_full_probabilities.json").write_text(json.dumps(details, indent=2))
    unseen = sorted(p for p in args.unseen_dir.glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if len(unseen) < 3:
        print("UNSEEN: not yet completed. Add at least three genuine external images to evidence/unseen/.")
    else:
        parity_hashes = {s["sha256"] for s in entries}
        unseen_hashes = set()
        unseen_rows = []
        for path in unseen:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in parity_hashes or digest in unseen_hashes:
                raise ValueError("Unseen photos must be different files from the parity photos and each other.")
            unseen_hashes.add(digest)
            output = post(args.url, path)
            unseen_rows.append({"image": path.name, "prediction": output["prediction"], "probability": round(output["confidence"], 6), "confidence_percent": round(output["confidence"]*100, 2), "cpu_ms": round(output["cpu_ms"], 3), "sha256": digest})
            print("UNSEEN:", unseen_rows[-1])
        write_csv("unseen_results.csv", unseen_rows)
    response = requests.post(args.url, files={"image": ("invalid.txt", BytesIO(b"This is not a leaf image."), "text/plain")}, timeout=30)
    error_body = response.json()
    invalid = {"test": "text file", "status": response.status_code, "message": error_body.get("error"), "pass": response.status_code == 400 and bool(error_body.get("error"))}
    print("INVALID:", invalid)
    write_csv("invalid_results.csv", [invalid])
    first = post(args.url, EVIDENCE / "parity_images" / entries[0]["filename"])
    import torch
    timing = {"image": first["filename"], "device": "CPU", "processor": platform.processor(), "system": platform.platform(), "python": platform.python_version(), "pytorch": torch.__version__, "measurement": "single prediction after warm-up; includes preprocessing, model forward and softmax; excludes upload/decoding and startup", "cpu_ms": first["cpu_ms"]}
    (EVIDENCE / "cpu_timing.json").write_text(json.dumps(timing, indent=2))
    print("CPU TIMING:", timing)
    if not all(r["pass"] for r in rows) or not invalid["pass"]:
        raise SystemExit("One or more checks failed; investigate before submitting.")
    print("Check the generated evidence files. Unseen provenance must be documented separately.")

if __name__ == "__main__":
    main()
