# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-28

### Added
- Installable `lightengine-ai` Python package (`pyproject.toml`, PEP 621
  metadata, src layout, bundled model artefacts, `py.typed` marker).
- High-level API: `ImageClassifier` (alias `LightEngine`) with
  `predict`, `predict_batch`, `predict_rgb`, `tta_rgb` and `info`.
  Accepts paths, bytes, binary file objects, Pillow images and NumPy arrays.
- Command line tool `lightengine` with `predict`, `serve`, `train` and
  `info` commands; also runnable as `python -m lightengine`.
- Batch prediction endpoint `POST /api/predict/batch`.
- Flask app factory `lightengine.webapp:create_app`; `/api/health` and
  `/api/metrics` now report the package version.
- Optional dependency groups: `web` (Flask), `test`, `dev`, `all`.
- Model directory resolution: explicit `model_dir`, then
  `$LIGHTENGINE_MODEL_DIR`, then user cache, then bundled artefacts.
- PyPI build check and trusted-publishing GitHub Actions workflows.
- `CHANGELOG.md`.

### Changed
- Package moved from top-level `classifier/`, `app.py`, `templates/`,
  `static/` and `models/` into `src/lightengine/`.
- Tests moved to `tests/` and extended for API, CLI, batch endpoint and
  packaged artefacts.
- `train_and_save` writes to a writable cache directory by default instead
  of the package directory.
- README rewritten for installation from PyPI and local development.

## [0.x] - Earlier

- Initial NumPy feature pipeline, MLP, Flask dashboard and synthetic
  dataset generator.
