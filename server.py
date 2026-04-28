# server.py -- Robust MNIST-like server with adaptive input shaping
import io
import time
from pathlib import Path
from typing import Tuple

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import tensorflow as tf
import cv2
import os
import logging

# ---------- CONFIG ----------
PROJECT_DIR = Path(__file__).resolve().parent   # use script dir
MODEL_PATH = PROJECT_DIR / "model.keras"
LABEL_MAP_PATH = PROJECT_DIR / "label_map.npy"
TOP_K = 3
DEBUG_DIR = PROJECT_DIR / "debug_images"
# ---------------------------

app = Flask(__name__)
CORS(app)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO)

# --- Load model + label map ---
if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}. Run the training script first.")
if not LABEL_MAP_PATH.exists():
    raise RuntimeError(f"Label map not found at {LABEL_MAP_PATH}. Run the training script first.")

print("Loading model from:", MODEL_PATH)
model = tf.keras.models.load_model(str(MODEL_PATH))
label_map = list(np.load(str(LABEL_MAP_PATH), allow_pickle=True))
NUM_CLASSES = len(label_map)
print(f"Model loaded with {NUM_CLASSES} classes.")

# Helpful logs
print("Model.input_shape:", model.input_shape)
print("Model.output_shape:", model.output_shape)

# ----------------- Helpers -----------------

def save_debug_img(img28, tag="mnist_cand"):
    """Save a 28x28 candidate (float32 0..1 or uint8) and return path."""
    a = np.array(img28)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a.squeeze(-1)
    # if float normalized 0..1
    if a.dtype != np.uint8:
        out = (np.clip(a, 0.0, 1.0) * 255.0).astype("uint8")
    else:
        out = a
    ts = str(int(time.time() * 1000))
    fname = DEBUG_DIR / f"{tag}_{ts}.png"
    Image.fromarray(out).save(fname)
    return str(fname)


def preprocess_mnist_like(pil_img: Image.Image) -> Tuple[np.ndarray, float]:
    """
    Simplified preprocessing for MNIST-like digits:
      - Convert to grayscale
      - Resize to 28x28
      - Invert if background is light (ensure white digits on black background)
      - Normalize to [0,1]
    Returns:
      - cand: (28,28,1) float32 normalized 0..1
      - fg_ratio: float (foreground fraction, approximated)
    """
    # 1. Convert to grayscale
    img = pil_img.convert("L")
    arr = np.array(img, dtype=np.uint8)

    # 2. Resize to 28x28 using interpolation
    arr = cv2.resize(arr, (28, 28), interpolation=cv2.INTER_AREA)

    # 3. Invert if the mean is > 128 (assuming light background, make digits white)
    if arr.mean() > 128:
        arr = 255 - arr

    # 4. Approximate foreground ratio (pixels > 0 after potential invert)
    fg_pixels = np.sum(arr > 0)
    total = 28 * 28
    fg_ratio = float(fg_pixels) / float(total)

    # 5. Normalize to 0..1 and add channel dim
    norm = arr.astype("float32") / 255.0
    cand = np.expand_dims(norm, -1)  # always return (28,28,1)
    return cand, fg_ratio


def ensure_model_input(img28: np.ndarray) -> np.ndarray:
    """
    Adapt the (28,28,1) or (28,28) candidate to the model.input_shape.
    Returns array shaped (1,28,28) or (1,28,28,1) as required, dtype float32, scaled 0..1.
    """
    a = np.array(img28)
    # normalize dtype
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    if a.max() > 1.0:
        a = a / 255.0

    # get model's expected input shape (e.g. (None,28,28) or (None,28,28,1))
    input_shape = model.input_shape  # e.g. (None, 28, 28) or (None, 28, 28, 1)
    # find rank expected (excluding batch dim)
    expected_rank = len(input_shape) - 1  # 2 or 3

    # drop trailing singleton channel if model expects rank-2 (28,28)
    if expected_rank == 2:
        # ensure a is (28,28)
        if a.ndim == 3 and a.shape[-1] == 1:
            a = a.squeeze(-1)
        if a.ndim != 2:
            raise ValueError(f"cannot coerce array to shape (28,28), got shape {a.shape}")
        a = np.expand_dims(a, 0)  # (1,28,28)
        return a.astype(np.float32)

    # if model expects rank-3 (28,28,1)
    if expected_rank == 3:
        # ensure a is (28,28,1)
        if a.ndim == 2:
            a = np.expand_dims(a, -1)
        if a.ndim == 3 and a.shape[-1] != 1:
            # if channel>1, convert to single channel by averaging
            a = np.mean(a, axis=-1, keepdims=True)
        a = np.expand_dims(a, 0)  # (1,28,28,1)
        return a.astype(np.float32)

    raise RuntimeError(f"Unsupported model.input_shape: {input_shape}")


def predict_from_array(img_arr: np.ndarray):
    x = ensure_model_input(img_arr)
    logging.info(f"Input to model.predict: shape={x.shape}, dtype={x.dtype}, min={x.min():.4f}, max={x.max():.4f}")
    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    conf = float(preds[idx])
    return idx, conf, preds


# ----------------- Routes -----------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "num_classes": NUM_CLASSES, "model_input_shape": model.input_shape})


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file in request"}), 400

    f = request.files["file"]
    data = f.read()
    if not data:
        return jsonify({"error": "Empty file"}), 400

    try:
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        return jsonify({"error": "Invalid image: " + str(e)}), 400

    try:
        # Preprocess with simplified pipeline
        cand, fg_ratio = preprocess_mnist_like(pil_img)

        # Save debug preprocessed image
        debug_path = save_debug_img(cand, tag="mnist_cand")

        # Predict
        idx, conf, preds = predict_from_array(cand)

        # Top-K
        top_idx = np.argsort(preds)[-TOP_K:][::-1]
        top = [
            {"index": int(i),
             "label": label_map[i] if i < len(label_map) else str(i),
             "confidence": float(preds[i])}
            for i in top_idx
        ]

        label = label_map[idx] if idx < len(label_map) else str(idx)

        logging.info(f"Predict: idx={idx}, label={label}, conf={conf:.4f}, fg={fg_ratio:.4f}, debug={debug_path}")

        return jsonify({
            "label": label,
            "index": int(idx),
            "confidence": float(conf),
            "top": top,
            "debug_image": debug_path
        })

    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction error: " + str(e)}), 500


# ----------------- Run Server -----------------
if __name__ == "__main__":
    # Run server (set debug=False for slightly fewer TF logs)
    app.run(host="0.0.0.0", port=5000, debug=True)
