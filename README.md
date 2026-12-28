# Light Engine AI: Low-Memory Image Classification System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Framework: Pure NumPy](https://img.shields.io/badge/Framework-Pure%20NumPy-orange.svg)](https://numpy.org/)
[![PyPI](https://img.shields.io/badge/PyPI-lightengine--ai-blue.svg)](https://pypi.org/project/lightengine-ai/)

An end-to-end, framework-free machine learning pipeline constructed completely from scratch using pure **NumPy**. By eliminating heavy ML runtimes like TensorFlow and OpenCV, **Light Engine AI** achieves a **~91–95% memory footprint reduction** (~52 MB peak RSS vs. ~600 MB standard baseline) while delivering high-accuracy classification and full model telemetry through an interactive web dashboard.

Developed as a B.Tech project at **Delhi Technological University (DTU)** under the supervision of **Prof. Sangita Kansal** and **Ms. Anju Kansal**.

---

## 🔑 Key Features

- **Zero ML Runtimes:** No TensorFlow, PyTorch, or OpenCV dependencies. Pure Python and NumPy array manipulation.
- **1,180-Dimensional Feature Engine:** Extracts 19 signal processing feature families (Gabor filters, HOG, LBP, Hu moments, Fourier spectra, GLCM, Haar wavelets, etc.).
- **From-Scratch Deep Learning:** Custom Multi-Layer Perceptron (MLP) featuring hand-written backpropagation, Adam optimizer, cosine learning rate decay, inverted dropout, and label smoothing.
- **Gradient Verification:** Analytic backpropagation verified via central finite-difference numerical gradient checking (`max rel error < 0.01`).
- **Test-Time Augmentation (TTA):** Robustness evaluation through multi-view ensemble consensus over 7 rotated and flipped variations.
- **Low-Memory Serving:** Lightweight Flask REST API with a peak process RSS of ~52 MB and a steady-state per-image working set of ~53 KB.
- **Interactive UI Dashboard:** Built-in web dashboard displaying real-time predictions, probability distribution charts, model parameters, precision/recall metrics, and confusion matrices.
- **Python API & CLI:** Install the package and call `ImageClassifier` from Python or use the `lightengine` command for prediction, training and serving.
- **Works Out of the Box:** Pre-trained model artefacts ship inside the installed package.

---

## 📦 Installation

Install from PyPI:

```bash
pip install lightengine-ai            # core library and CLI
pip install "lightengine-ai[web]"     # + Flask web dashboard
pip install "lightengine-ai[all]"     # same as [web]
```

Requirements: Python 3.9+ and NumPy. Pillow is installed with the core package for image decoding.

For local development from a clone:

```bash
git clone https://github.com/harshit2k9/LightEngine-AI.git
cd LightEngine-AI
pip install -e ".[web,test]"
```

Model artefacts are looked up in this order:

1. An explicit `model_dir` argument (or `--model-dir` on the CLI).
2. The `LIGHTENGINE_MODEL_DIR` environment variable.
3. The per-user cache directory (`~/.cache/lightengine` on Linux, `~/Library/Caches/lightengine` on macOS, `%LOCALAPPDATA%\lightengine` on Windows).
4. The pre-trained artefacts bundled with the package.

---

## 🚀 Quick Start

### Python API

```python
from lightengine import ImageClassifier

clf = ImageClassifier()
result = clf.predict("circle.png")

print(result["prediction"], result["confidence"])
print(result["probabilities"])
print(result["tta"])            # 7-view test-time augmentation consensus
```

`predict` accepts a file path, raw `bytes`, a binary file object, a Pillow image or a NumPy array. `predict_batch([...])` classifies several images. Use `use_tta=False` and `include_thumbnail=False` for faster, smaller results.

Classify raw bytes without creating an object:

```python
from lightengine import classify_bytes

data = open("circle.png", "rb").read()
res = classify_bytes(data)
```

### Command Line Interface

```bash
lightengine info                              # model details
lightengine predict circle.png                # one image
lightengine predict a.png b.png --json        # batch, JSON output
lightengine predict circle.png --no-tta       # skip TTA (faster)
lightengine serve --host 0.0.0.0 --port 5000  # web dashboard (needs [web])
lightengine train --per-class 400 --output ./my-model
python -m lightengine info                    # module form also works
```

### Web Dashboard

```bash
lightengine serve
# open http://localhost:5000
```

For production use, run the WSGI entry point with a server such as gunicorn:

```bash
pip install gunicorn
gunicorn -w 1 -b 127.0.0.1:5000 "lightengine.webapp:app"
```

API endpoints:

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Dashboard UI |
| `POST` | `/api/predict` | Classify one uploaded image (`file` field) |
| `POST` | `/api/predict/batch` | Classify several uploaded images (`files` field) |
| `GET` | `/api/metrics` | Training metrics and history |
| `GET` | `/api/health` | Liveness, version and model info |

---

## 🛠️ System Architecture

```text
┌─────────────────────────────────────────────────────────┐
│                    Browser / Client                     │
└────────────────────────────┬────────────────────────────┘
                             │ POST /api/predict (Multipart)
                             ▼
┌─────────────────────────────────────────────────────────┐
│                    Flask REST API                       │
│  ├── 1. imageio.decode_image (Bilinear resize to 64x64) │
│  ├── 2. features.extract_features (1180-dim vector)     │
│  ├── 3. Scaler.transform (Z-score normalization)        │
│  ├── 4. MLP.predict_proba (Softmax output)              │
│  └── 5. TTA consensus averaging (7 geometric views)     │
└────────────────────────────┬────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────┐
│               Interactive Web Dashboard                 │
│  ├── Predictions & Confidence Tiers                     │
│  ├── Softmax Probabilities & Margin Analysis            │
│  └── Model Metrics, Loss History & Confusion Matrix     │
└─────────────────────────────────────────────────────────┘
```

---

## 📊 Feature Extraction Pipeline (1,180 Dimensions)

The feature engine transforms a $64\times64\times3$ image into a fixed 1,180-dimensional descriptor spanning 19 feature family categories:

| Feature Family | Dimension | Description |
| :--- | :---: | :--- |
| `colour` | 19 | Channel statistics, 8-bin hue histogram, saturation/value splits |
| `colour_moments` | 6 | Circular hue mean and variance weighted by saturation |
| `hue_cooc` | 16 | Joint 4x4 co-occurrence histogram of neighboring hue/saturation pairs |
| `edge_direction` | 16 | Magnitude-weighted histogram of edge orientations over $[0, 2\pi)$ |
| `texture_lbp` | 59 | Local Binary Patterns (8-neighbor binary codes) mapped to uniform bins |
| `gabor_bank` | 48 | Filter responses across 4 scales $\times$ 4 orientations Gabor kernels |
| `blob_log` | 4 | Scale-normalized Laplacian-of-Gaussian ($\sigma^2 \nabla^2 G$) peak counts |
| `edges_sobel` | 6 | Sobel $G_x, G_y$ gradient magnitude statistics and angle moments |
| `orientation_hog` | 144 | Histogram of Oriented Gradients ($4\times4$ cell grid $\times$ 9 orientation bins) |
| `edges_canny` | 4 | Non-max suppression along gradient direction with double-thresholding |
| `shape_region` | 21 | Otsu mask properties: centroid, spread, extent, quadrant distribution |
| `hu_moments` | 7 | Seven log-compressed scale, rotation, and translation invariant moments |
| `fourier_rings` | 8 | Radial band energy distribution of 2D Fourier spectra ($|\mathcal{F}(u,v)|^2$) |
| `autocorr` | 4 | Profile autocorrelation $r(\tau)$ along row/column spatial projections |
| `wavelet_haar` | 9 | 3-level Haar wavelet decomposition statistics |
| `glcm_texture` | 4 | Gray-Level Co-occurrence Matrix stats: contrast, energy, entropy, correlation |
| `contrast_glcm` | 5 | Neighborhood absolute-difference statistics across H/V/D directions |
| `layout_blocks` | 32 | $4\times4$ spatial grid block means and standard deviations of luma |
| `thumbnail_rgb` | 768 | Raw downsampled $16\times16\times3$ RGB representation for global layout |

---

## 📈 Performance Benchmarks

Measured on a synthetic 4-class shape benchmark (`circles`, `rings`, `horizontal_bars`, `vertical_bars`) against standard baseline deployments:

| Metric | Light Engine AI | TensorFlow Baseline | OpenCV Baseline | Reduction vs. TF |
| :--- | :---: | :---: | :---: | :---: |
| **Process Peak RSS** | **~52 MB** | ~550–600 MB | ~90–120 MB | **~91%** |
| **Retained Per-Image Set** | **53 KB** | MB-scale tensors | 3–25 MB | **>99%** |
| **Model Checkpoint Size** | **299 KB (.npz)** | 10–100 MB | N/A | **>99%** |
| **Dependency Install Size** | **~51 MB** | ~600 MB+ | ~150 MB | **~92%** |
| **Validation Accuracy** | **100.0%** | — | — | — |

---

> **Benchmark scope:** the four labels are procedurally generated geometric shapes, not a representative real-world image dataset. The reported 100% validation accuracy applies only to this synthetic task. The memory comparisons are environment- and baseline-dependent; publish the benchmark script, hardware/software versions, repeated measurements and raw results before treating the percentages as independently reproducible claims.

## 🧪 Testing & Development

```bash
pip install -e ".[web,test,dev]"
python -m pytest -q
```

The test suite covers:
- Feature vector dimensionality and finite checks
- Bilinear resize alignment
- Softmax probability normalisation
- Numerical gradient checking against finite differences
- Training convergence, persistence and bundled artefacts
- Public Python API (paths, bytes, file objects, Pillow images, NumPy arrays, batches)
- CLI commands (`predict`, `info`)
- Flask API single/batch prediction and error handling

Build and validate the distribution locally:

```bash
python -m build
python -m twine check dist/*
pip install dist/lightengine_ai-*.whl
```

## 📜 Repository Layout

```text
LightEngine-AI/
├── pyproject.toml               # Package metadata, deps, entry points
├── CHANGELOG.md
├── MANIFEST.in
├── src/lightengine/
│   ├── __init__.py              # Public API exports
│   ├── _version.py              # Package version
│   ├── py.typed                 # PEP 561 marker
│   ├── engine.py                # ImageClassifier high-level API
│   ├── cli.py                   # `lightengine` command line tool
│   ├── webapp.py                # Flask app factory and routes
│   ├── imageio.py               # Stream decoding & bilinear resize (NumPy)
│   ├── features.py              # 19 signal processing feature families
│   ├── model.py                 # Custom MLP, backpropagation, Adam, grad check
│   ├── dataset.py               # Procedural rendering, scaling & persistence
│   ├── models/                  # Bundled model.npz and meta.json
│   ├── templates/index.html     # Dashboard UI
│   └── static/                  # Dashboard JS and CSS
├── tests/test_classifier.py     # Test suite
└── .github/workflows/           # Tests, build check and PyPI publishing
```

## 📤 Releasing to PyPI

1. Update the version in `src/lightengine/_version.py` and `CHANGELOG.md`.
2. Run `python -m build && python -m twine check dist/*`.
3. Create a GitHub release (tag `vX.Y.Z`). The `publish.yml` workflow builds the sdist and wheel and uploads them with PyPI trusted publishing.
4. One-time setup: add this repository as a trusted publisher in the PyPI project settings (workflow file `publish.yml`, environment `pypi`).

Manual upload is also possible with `python -m twine upload dist/*` using a PyPI API token.

---

## 🎓 Academic Credit & Citation

This project was developed at **Delhi Technological University (DTU)** for the subject *MC103: Python Programming* in partial fulfillment for the degree of **B.Tech in Mathematics & Computing**.

- **Author:** Harshit Kumar (26/B05/011)
- **Department:** Department of Applied Mathematics, Delhi Technological University
- **Supervisors:** Prof. Sangita Kansal & Ms. Anju Kansal

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## Reproducibility and intended use

The included dataset generator renders circles, rings and bar patterns in code. It is useful for validating the feature pipeline, MLP implementation, gradient calculations and serving path, but it does not establish generalization to natural images. Do not describe the current accuracy as real-world image-classification performance. For a stronger research result, add a documented external dataset, fixed train/validation/test splits, per-class metrics, repeated-seed variance and a reproducible memory benchmark with matched baseline settings.

The Flask endpoint accepts uploaded images for inference. Keep this demo local or behind an authenticated, rate-limited deployment; do not expose it as a public inference service without request throttling, operational monitoring and a privacy/retention policy.
