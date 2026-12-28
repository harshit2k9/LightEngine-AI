"""
Light Engine AI — a low-memory image classification system in pure NumPy.

Public API
----------
- `ImageClassifier` (alias `LightEngine`): high-level inference class.
- `extract_features`, `FEAT_DIM`, `FEATURE_SPECS`: feature pipeline.
- `decode_image`, `encode_png`, `resize_bilinear`: image I/O helpers.
- `MLP`, `train_model`, `gradient_check`: from-scratch neural network.
"""

from ._version import __version__
from .engine import ImageClassifier, LightEngine, classify_bytes, get_classifier
from .features import FEAT_DIM, FEATURE_SPECS, extract_features, feature_names
from .imageio import decode_image, encode_png, resize_bilinear

__all__ = [
    "__version__",
    "ImageClassifier",
    "LightEngine",
    "classify_bytes",
    "get_classifier",
    "extract_features",
    "feature_names",
    "FEAT_DIM",
    "FEATURE_SPECS",
    "decode_image",
    "encode_png",
    "resize_bilinear",
]
