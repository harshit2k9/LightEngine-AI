"""
End-to-end test suite for Light Engine AI.

Run with:  python -m pytest -q
Covers: feature dimensions, resize correctness, softmax/gradient math,
training convergence on synthetic data, the public Python API, the CLI and
the Flask API happy/error paths.
"""

import io
import json
import os
import tempfile

import numpy as np

from lightengine import dataset as D
from lightengine import features as F
from lightengine import imageio as IO
from lightengine import model as M


def test_feature_dimension():
    rng = np.random.default_rng(0)
    f = F.extract_features(rng.random((64, 64, 3), dtype=np.float32))
    assert f.shape == (F.FEAT_DIM,)
    assert sum(d for _, _, d in F.FEATURE_SPECS) == F.FEAT_DIM
    assert len(F.feature_names()) == F.FEAT_DIM
    assert np.isfinite(f).all()


def test_resize_preserves_constants_and_shape():
    flat = np.full((137, 91, 3), 0.5, dtype=np.float32)
    out = IO.resize_bilinear(flat, (64, 64))
    assert out.shape == (64, 64, 3)
    assert np.allclose(out, 0.5, atol=1e-6)          # constant stays constant
    ramp = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (200, 1))[..., None]
    ramp = np.repeat(ramp, 3, axis=2)
    small = IO.resize_bilinear(ramp, (50, 50))
    assert np.allclose(small[0, :, 0], np.linspace(small[0, 0, 0], small[0, -1, 0], 50),
                       atol=0.05)                    # linear map stays ~linear


def test_softmax_rows_sum_to_one():
    z = np.random.default_rng(3).normal(size=(16, 7))
    p = M.softmax(z.astype(np.float32))
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)


def test_gradient_check_passes():
    net = M.MLP(F.FEAT_DIM, 24, 4, seed=5)
    X = np.random.default_rng(4).random((8, F.FEAT_DIM)).astype(np.float32)
    Y = M.one_hot(np.array([0, 1, 2, 3, 0, 1, 2, 3]), 4)
    err = M.gradient_check(net, X, Y)
    assert err < 0.05, f"backprop mismatch: {err}"    # float32 noise floor


def test_training_converges_and_persists():
    with tempfile.TemporaryDirectory() as tmp:
        meta = D.train_and_save(per_class=60, hidden=64, epochs=40,
                                verbose=False, model_dir=tmp)
        rep = meta["val_report"]
        assert rep["accuracy"] > 0.9, rep
        assert len(meta["history"]) >= 5              # early stopping not too eager
        assert os.path.isfile(os.path.join(tmp, "model.npz"))
        assert os.path.isfile(os.path.join(tmp, "meta.json"))
        net, sc, m2 = D.load_artifacts(tmp)
        assert m2["classes"] == D.CLASSES
        img = D.RENDERERS["rings"](np.random.default_rng(11), size=64)
        x = sc.transform(F.extract_features(img)[None, :])
        assert int(net.predict_proba(x).argmax()) == D.CLASSES.index("rings")


def test_bundled_artifacts_load():
    net, sc, meta = D.load_artifacts(D.bundled_model_dir())
    assert meta["classes"] == D.CLASSES
    assert meta["val_report"]["accuracy"] > 0.9
    assert net.predict_proba(sc.transform(
        np.zeros((1, F.FEAT_DIM), dtype=np.float32))).shape == (1, len(D.CLASSES))


def test_public_api_predict_sources():
    from lightengine import ImageClassifier, get_classifier
    from PIL import Image

    clf = ImageClassifier()
    assert clf.info()["classes"] == D.CLASSES
    assert get_classifier() is get_classifier()

    img = D.RENDERERS["circles"](np.random.default_rng(21), size=64)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    png = buf.getvalue()

    for source in (png, pil, img, io.BytesIO(png)):
        res = clf.predict(source)
        assert res["prediction"] == "circles"
        assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-3
        assert res["tta"]["n_views"] == 7

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "circle.png")
        with open(path, "wb") as fh:
            fh.write(png)
        res = clf.predict(path)
        assert res["prediction"] == "circles"
        assert res["filename"] == "circle.png"
        batch = clf.predict_batch([path, path], include_thumbnail=False)
        assert len(batch) == 2
        assert all("thumbnail_png_base64" not in r for r in batch)


def test_cli_predict_and_info():
    from contextlib import redirect_stdout
    from lightengine import cli
    from PIL import Image

    img = D.RENDERERS["vertical_bars"](np.random.default_rng(5), size=64)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bars.png")
        Image.fromarray((img * 255).astype(np.uint8)).save(path)

        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli.main(["predict", path, "--json", "--no-tta"])
        assert rc == 0
        payload = json.loads(out.getvalue())
        assert payload["prediction"] == "vertical_bars"
        assert payload["tta"] is None

        out = io.StringIO()
        with redirect_stdout(out):
            assert cli.main(["info", "--json"]) == 0
        assert json.loads(out.getvalue())["classes"] == D.CLASSES

        assert cli.main(["predict", os.path.join(tmp, "missing.png")]) == 1


def test_flask_api_end_to_end():
    from lightengine import webapp as A
    client = A.app.test_client()

    # health + metrics
    health = client.get("/api/health").get_json()
    assert health["status"] == "ok"
    assert health["version"]
    mets = client.get("/api/metrics").get_json()
    assert mets["val_report"]["accuracy"] > 0.9

    # frontend renders
    html = client.get("/").get_data(as_text=True)
    assert "NumPy Image Classifier" in html and "/api/predict" not in html.split("<form")[0]

    # a real prediction from rendered PNG bytes
    from PIL import Image
    img = D.RENDERERS["circles"](np.random.default_rng(21), size=64)
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(buf, format="PNG")
    png = buf.getvalue()
    resp = client.post("/api/predict",
                       content_type="multipart/form-data",
                       data={"file": (io.BytesIO(png), "c.png")})
    assert resp.status_code == 200
    j = resp.get_json()
    assert j["prediction"] == "circles"
    assert abs(sum(j["probabilities"].values()) - 1.0) < 1e-3
    assert j["preprocessing"]["feature_vector_dim"] == F.FEAT_DIM

    # batch endpoint
    batch = client.post("/api/predict/batch",
                        content_type="multipart/form-data",
                        data={"files": [(io.BytesIO(png), "a.png"),
                                        (io.BytesIO(png), "b.png")]})
    assert batch.status_code == 200
    bj = batch.get_json()
    assert bj["count"] == 2
    assert [r["filename"] for r in bj["results"]] == ["a.png", "b.png"]
    assert all(r["prediction"] == "circles" for r in bj["results"])
    empty_batch = client.post("/api/predict/batch", data={})
    assert empty_batch.status_code == 400

    # error paths
    bad = client.post("/api/predict", content_type="multipart/form-data",
                      data={"file": (io.BytesIO(b"junk"), "x.png")})
    assert bad.status_code == 400 and "decode" in bad.get_json()["error"].lower()
    ext = client.post("/api/predict", content_type="multipart/form-data",
                      data={"file": (io.BytesIO(b"MZ"), "evil.exe")})
    assert ext.status_code == 400
    empty = client.post("/api/predict", data={})
    assert empty.status_code == 400


if __name__ == "__main__":
    for fn in [test_feature_dimension, test_resize_preserves_constants_and_shape,
               test_softmax_rows_sum_to_one, test_gradient_check_passes,
               test_training_converges_and_persists, test_bundled_artifacts_load,
               test_public_api_predict_sources, test_cli_predict_and_info,
               test_flask_api_end_to_end]:
        fn()
        print(f"PASS  {fn.__name__}")
    print("All tests passed.")
