"""
Flask backend — image upload + NumPy classification API.

Endpoints
---------
GET  /                  frontend (templates/index.html)
POST /api/predict       multipart image upload -> full JSON result
POST /api/predict/batch multipart upload of several files -> JSON list
GET  /api/metrics       training/validation metrics for the dashboard
GET  /api/health        liveness + model info

The uploaded file is never written to disk: bytes are read once (capped at
MAX_CONTENT_LENGTH), decoded, featurised and classified in memory.

Run with `lightengine serve` or a WSGI server:
    gunicorn "lightengine.webapp:app"
"""

from __future__ import annotations

import time

from flask import Flask, jsonify, render_template, request

from . import features as F
from ._version import __version__
from .engine import get_classifier

ALLOWED_EXTS = {"png", "jpg", "jpeg", "bmp", "gif", "webp"}
MAX_CONTENT_LENGTH = 8 * 1024 * 1024   # 8 MB upload cap (memory guard)


def create_app(model_dir=None) -> Flask:
    """Create a configured Flask application."""
    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    flask_app.config["ALLOWED_EXTS"] = set(ALLOWED_EXTS)
    flask_app.config["LIGHTENGINE_MODEL_DIR"] = model_dir

    clf = get_classifier(model_dir)

    def _validate_upload(f):
        """Return (error_message, bytes) for one uploaded file."""
        if not f or f.filename == "":
            return "Empty filename; choose an image first.", None
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext not in flask_app.config["ALLOWED_EXTS"]:
            return (f"Extension '.{ext}' not allowed. "
                    f"Use one of {sorted(flask_app.config['ALLOWED_EXTS'])}."), None
        data = f.read()
        if len(data) == 0:
            return "Uploaded file is empty.", None
        return None, data

    def classify_bytes(data: bytes) -> dict:
        """Full inference pipeline for one image's raw bytes."""
        return clf.predict(data)

    def tta_predict(rgb):
        """Compatibility helper: TTA prediction for an RGB array."""
        return clf.tta_rgb(rgb)

    # ------------------------------------------------------------------ routes
    @flask_app.route("/")
    def index():
        return render_template("index.html")

    @flask_app.route("/api/predict", methods=["POST"])
    def predict():
        if "file" not in request.files:
            return jsonify({"error": "No file part named 'file' in the multipart form."}), 400
        f = request.files["file"]
        error, data = _validate_upload(f)
        if error:
            return jsonify({"error": error}), 400
        try:
            result = classify_bytes(data)
        except Exception as exc:               # corrupt / unsupported image bytes
            return jsonify({"error": f"Could not decode image: {exc}"}), 400
        result["filename"] = f.filename
        result["bytes_received"] = len(data)
        return jsonify(result)

    @flask_app.route("/api/predict/batch", methods=["POST"])
    def predict_batch():
        files = request.files.getlist("files") or request.files.getlist("file")
        if not files:
            return jsonify({"error": "No files uploaded; use field 'files' "
                                     "(or 'file') in the multipart form."}), 400
        results = []
        for f in files:
            error, data = _validate_upload(f)
            if error:
                return jsonify({"error": f"{f.filename}: {error}"}), 400
            try:
                result = classify_bytes(data)
            except Exception as exc:
                return jsonify({"error": f"{f.filename}: Could not decode image: {exc}"}), 400
            result["filename"] = f.filename
            result["bytes_received"] = len(data)
            results.append(result)
        return jsonify({"count": len(results), "results": results})

    @flask_app.route("/api/metrics")
    def metrics():
        meta = clf.meta
        keep = ["classes", "feature_dim", "hidden", "depth", "n_train", "n_val", "params",
                "train_seconds", "val_report", "confusion_matrix",
                "gradient_check_max_rel_err"]
        out = {k: meta[k] for k in keep}
        out["architecture"] = (f"MLP [{meta['feature_dim']} -> "
                               + " -> ".join(f"{meta['hidden']}" * meta.get("depth", 1))
                               + f" -> {len(meta['classes'])}] "
                                 "(ReLU, dropout 0.30, He init)")
        out["loss"] = "categorical cross-entropy + L2 (1e-4), label smoothing 0.05"
        out["optimiser"] = "Adam (hand-written), cosine LR decay, early stopping"
        out["feature_families"] = [{"name": n, "dim": d} for n, _, d in F.FEATURE_SPECS]
        out["history"] = meta["history"]
        out["version"] = __version__
        return jsonify(out)

    @flask_app.route("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "version": __version__,
            "model": "model.npz",
            "model_dir": clf.model_dir,
            "classes": clf.classes,
        })

    # Expose helpers on the Flask app for tests and embedding.
    flask_app.classifier = clf  # type: ignore[attr-defined]
    flask_app.classify_bytes = classify_bytes  # type: ignore[attr-defined]
    flask_app.tta_predict = tta_predict  # type: ignore[attr-defined]
    return flask_app


app = create_app()
CLASSES = app.classifier.classes

if __name__ == "__main__":  # pragma: no cover
    app.run(host="0.0.0.0", port=5000, debug=False)
