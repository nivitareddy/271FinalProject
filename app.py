import os
import re
import subprocess
import sys
import time
from flask import Flask, jsonify, render_template, request, send_from_directory
from torchvision import datasets

from explain import data_transform

app = Flask(__name__)

SCRIPT_PATH = "explain_per_image.py"
WEIGHTS_PATH = "trained_model.pth"
DATA_DIR = "data/test_set"
OUT_DIR = "explanations"
PRESELECTED_INDICES = [0, 1, 2, 1000, 1001, 1002]

dataset = datasets.ImageFolder(DATA_DIR, transform=data_transform)


def build_choices():
    choices = []
    for idx in PRESELECTED_INDICES:
        if 0 <= idx < len(dataset):
            _, label_idx = dataset.samples[idx]
            class_label = dataset.classes[label_idx]
            choices.append({
                "index": idx,
                "label": f"{class_label} (index {idx})",
            })
    return choices


@app.route("/")
def index():
    return render_template("index.html", choices=build_choices())


@app.route("/explanations/<path:filename>")
def serve_explanation(filename):
    return send_from_directory(OUT_DIR, filename)


@app.route("/run-xai", methods=["POST"])
def run_xai():
    data = request.get_json(silent=True) or {}
    idx = int(data.get("index", -1))
    skip_slow = bool(data.get("skip_slow", True))

    if idx not in PRESELECTED_INDICES or idx < 0 or idx >= len(dataset):
        return jsonify({"error": "Selected index is not in the preselected set."}), 400

    os.makedirs(OUT_DIR, exist_ok=True)
    cmd = [
        sys.executable,
        SCRIPT_PATH,
        "--weights", WEIGHTS_PATH,
        "--data", DATA_DIR,
        "--out", OUT_DIR,
        "--index", str(idx),
    ]
    if skip_slow:
        cmd.append("--skip-slow")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return jsonify({
            "error": "Explanation script failed.",
            "details": proc.stderr.strip() or proc.stdout.strip(),
        }), 500

    match = re.search(r"true=(\S+),\s*pred=(\S+)\s*\(([0-9.]+)\)", proc.stdout)
    true_class = match.group(1) if match else "unknown"
    pred_class = match.group(2) if match else "unknown"
    confidence = float(match.group(3)) if match else None

    bust = int(time.time() * 1000)
    return jsonify({
        "index": idx,
        "true_class": true_class,
        "prediction": pred_class,
        "confidence": confidence,
        "primary_url": f"/explanations/{idx}_primary_attribution.png?v={bust}",
        "layer_url": f"/explanations/{idx}_layer_attribution.png?v={bust}",
        "neuron_url": f"/explanations/{idx}_neuron_attribution.png?v={bust}",
    })


if __name__ == "__main__":
    app.run(debug=False, threaded=False, port=5001)