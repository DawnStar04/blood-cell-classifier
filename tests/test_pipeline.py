"""Runs the whole project on tiny synthetic data: train -> evaluate -> export -> API."""
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from bloodcells import evaluate, export_onnx, train
from bloodcells.models import build_model, load_checkpoint
from bloodcells.preprocessing import CLASS_NAMES, preprocess


@pytest.fixture(scope="module", params=["small_cnn", "resnet18"])
def run_dir(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(path)
        f1 = train.main(["--model", request.param, "--synthetic", "--no-pretrained", "--epochs", "4",
                         "--batch-size", "32", "--image-size", "28", "--workers", "0",
                         "--backbone-lr-factor", "1", "--out", "artifacts/m.pt"])
        evaluate.main(["--checkpoint", "artifacts/m.pt"])
        results = export_onnx.main(["--checkpoint", "artifacts/m.pt", "--runs", "5"])
    return path / "artifacts", f1, results


def test_preprocess():
    x = preprocess(np.zeros((2, 28, 28, 3), dtype=np.uint8))
    assert x.shape == (2, 3, 28, 28) and x.dtype == np.float32


@pytest.mark.parametrize("name", ["small_cnn", "resnet18"])
def test_output_shape(name):
    assert build_model(name, pretrained=False)(torch.randn(2, 3, 64, 64)).shape == (2, 8)


def test_learns_easy_data(run_dir):
    assert run_dir[1] > 0.5  # guessing would score about 0.1


def test_files_written(run_dir):
    for name in ["m_test_report.json", "m_confusion_matrix.png", "m_gradcam.png", "benchmark.json"]:
        assert (run_dir[0] / name).stat().st_size > 0


def test_onnx_matches_pytorch(run_dir):
    model, _ = load_checkpoint(run_dir[0] / "m.pt")
    x = np.random.default_rng(0).normal(size=(5, 3, 28, 28)).astype(np.float32)
    expected = export_onnx.torch_predictor(model)(x)
    np.testing.assert_allclose(export_onnx.onnx_predictor(run_dir[0] / "model_fp32.onnx")(x), expected, atol=1e-3)


def test_int8_is_smaller(run_dir):
    assert run_dir[2]["onnx_int8"]["size_mb"] < 0.5 * run_dir[2]["onnx_fp32"]["size_mb"]


def test_api(run_dir, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(run_dir[0] / "model_int8.onnx"))
    from api.main import app
    buf = io.BytesIO(); Image.new("RGB", (100, 80), "purple").save(buf, "PNG")
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        body = client.post("/predict", files={"file": ("c.png", buf.getvalue(), "image/png")}).json()
        assert body["label"] in CLASS_NAMES and abs(sum(body["probabilities"].values()) - 1) < 0.01
        assert client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
