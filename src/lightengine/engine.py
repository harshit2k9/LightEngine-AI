"""
High-level inference API for Light Engine AI.

Example
-------
>>> from lightengine import ImageClassifier
>>> clf = ImageClassifier()
>>> result = clf.predict("circle.png")
>>> result["prediction"], result["confidence"]
('circles', 0.99...)
"""

from __future__ import annotations

import base64
import os
import time
from typing import Any, Iterable

import numpy as np

from . import dataset as D
from . import features as F
from . import imageio as IO

__all__ = ["ImageClassifier", "LightEngine", "classify_bytes", "get_classifier"]

_ENGINE_CACHE: dict[str, "ImageClassifier"] = {}


class ImageClassifier:
    """NumPy image classifier loaded from a model directory.

    Parameters
    ----------
    model_dir : str | os.PathLike | None
        Directory with `model.npz` and `meta.json`. When omitted, the engine
        searches $LIGHTENGINE_MODEL_DIR, then the user cache directory, then
        the artefacts bundled with the package.
    """

    def __init__(self, model_dir=None):
        self.model_dir = os.fspath(model_dir) if model_dir else None
        self.net, self.scaler, self.meta = D.load_artifacts(model_dir)
        self.classes = list(self.meta["classes"])
        self.feature_dim = int(self.meta.get("feature_dim", F.FEAT_DIM))

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        """Short description of the loaded model."""
        return {
            "classes": list(self.classes),
            "feature_dim": self.feature_dim,
            "hidden": self.meta.get("hidden"),
            "depth": self.meta.get("depth"),
            "params": self.meta.get("params"),
            "accuracy": (self.meta.get("val_report") or {}).get("accuracy"),
            "model_dir": self.model_dir,
        }

    # ------------------------------------------------------------- input prep
    def _to_rgb(self, source) -> np.ndarray:
        """Convert a path, bytes, file object, PIL image or array to RGB."""
        if isinstance(source, np.ndarray):
            return IO.prepare_array(source, size=F.IMG_SIZE)
        if isinstance(source, (bytes, bytearray, memoryview)):
            return IO.decode_image(bytes(source), size=F.IMG_SIZE)
        if isinstance(source, (str, os.PathLike)):
            with open(source, "rb") as fh:
                return IO.decode_image(fh.read(), size=F.IMG_SIZE)
        if hasattr(source, "read"):
            data = source.read()
            if isinstance(data, str):
                raise TypeError("file objects must be opened in binary mode")
            return IO.decode_image(data, size=F.IMG_SIZE)
        if hasattr(source, "convert") and hasattr(source, "size"):  # PIL image
            return IO.decode_pil(source, size=F.IMG_SIZE)
        raise TypeError(
            "unsupported image source; pass a path, bytes, binary file object, "
            "PIL image or numpy array"
        )

    # --------------------------------------------------------------- inference
    def predict_proba_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Class probabilities for one (H,W,3) float RGB array."""
        raw = F.extract_features(rgb)
        X = self.scaler.transform(raw[None, :])
        return self.net.predict_proba(X)[0]

    def tta_rgb(self, rgb: np.ndarray) -> dict:
        """Average class probabilities over 7 rotated/flipped views."""
        views = [rgb]
        for k in (1, 2, 3):
            views.append(np.ascontiguousarray(np.rot90(rgb, k)))
        views.append(np.ascontiguousarray(rgb[:, ::-1]))
        views.append(np.ascontiguousarray(np.rot90(rgb[:, ::-1], 1)))
        views.append(np.ascontiguousarray(np.rot90(rgb[:, ::-1], 3)))
        stack = np.stack([F.extract_features(v) for v in views])
        probs = self.net.predict_proba(self.scaler.transform(stack)).mean(axis=0)
        order = np.argsort(probs)[::-1]
        top = int(order[0])
        return {
            "n_views": len(views),
            "prediction": self.classes[top],
            "confidence": round(float(probs[top]), 4),
            "probabilities": {self.classes[i]: round(float(probs[i]), 4)
                              for i in range(len(self.classes))},
        }

    def predict_rgb(self, rgb: np.ndarray, *, use_tta: bool = True,
                    include_thumbnail: bool = True,
                    include_tta: bool | None = None) -> dict:
        """Full prediction result for one (H,W,3) float RGB array."""
        if include_tta is not None:                 # legacy keyword alias
            use_tta = include_tta
        t0 = time.perf_counter()
        raw_feats = F.extract_features(rgb)
        X = self.scaler.transform(raw_feats[None, :])
        probs = self.net.predict_proba(X)[0]
        order = np.argsort(probs)[::-1]
        top = int(order[0])
        p_top, p_second = float(probs[top]), float(probs[order[1]])
        margin = p_top - p_second
        if margin > 0.5:
            conf_label = "high"
        elif margin > 0.2:
            conf_label = "medium"
        else:
            conf_label = "low"
        elapsed_ms = (time.perf_counter() - t0) * 1000

        result: dict[str, Any] = {
            "prediction": self.classes[top],
            "prediction_index": top,
            "confidence": round(p_top, 4),
            "confidence_level": conf_label,
            "runner_up": self.classes[int(order[1])],
            "runner_up_probability": round(p_second, 4),
            "decision_margin": round(margin, 4),
            "probabilities": {self.classes[i]: round(float(probs[i]), 4)
                              for i in range(len(self.classes))},
            "tta": self.tta_rgb(rgb) if use_tta else None,
            "preprocessing": {
                "input_shape_decoded": list(rgb.shape),
                "resized_to": [F.IMG_SIZE, F.IMG_SIZE],
                "normalisation": "float32 in [0,1], then z-scored by train-set scaler",
                "feature_vector_dim": int(raw_feats.shape[0]),
                "entropy_bits": round(float(-(probs * np.log(probs + 1e-12)).sum()), 4),
            },
            "timings_ms": {"end_to_end": round(elapsed_ms, 2)},
        }
        if include_thumbnail:
            result["thumbnail_png_base64"] = base64.b64encode(
                IO.encode_png(rgb)).decode("ascii")
        return result

    def predict(self, source, *, use_tta: bool = True,
                include_thumbnail: bool = True) -> dict:
        """Predict the class of one image.

        `source` can be a filesystem path, raw bytes, a binary file object,
        a Pillow image or a numpy array.
        """
        rgb = self._to_rgb(source)
        if isinstance(source, (str, os.PathLike)):
            result = self.predict_rgb(rgb, use_tta=use_tta,
                                      include_thumbnail=include_thumbnail)
            result["filename"] = os.path.basename(os.fspath(source))
            return result
        return self.predict_rgb(rgb, use_tta=use_tta,
                                include_thumbnail=include_thumbnail)

    def predict_batch(self, sources: Iterable, *, use_tta: bool = True,
                      include_thumbnail: bool = False) -> list[dict]:
        """Predict a sequence of images; returns one result dict per image."""
        results = []
        for source in sources:
            res = self.predict(source, use_tta=use_tta,
                               include_thumbnail=include_thumbnail)
            if isinstance(source, (str, os.PathLike)):
                res["filename"] = os.path.basename(os.fspath(source))
            results.append(res)
        return results


# Short alias used in the documentation.
LightEngine = ImageClassifier


def get_classifier(model_dir=None) -> ImageClassifier:
    """Return a cached `ImageClassifier` for `model_dir`."""
    key = os.fspath(model_dir) if model_dir else ""
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = ImageClassifier(model_dir)
    return _ENGINE_CACHE[key]


def classify_bytes(data: bytes, model_dir=None, *, use_tta: bool = True) -> dict:
    """Convenience wrapper: raw image bytes -> prediction dict."""
    return get_classifier(model_dir).predict(data, use_tta=use_tta)
