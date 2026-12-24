"""Export to ONNX, quantize to INT8, then compare size, CPU latency and test macro-F1.

    python -m bloodcells.export_onnx --checkpoint artifacts/resnet18.pt
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import f1_score

from .data import load_split
from .models import load_checkpoint
from .preprocessing import preprocess


class Calibration(CalibrationDataReader):
    """Real images that show the quantizer what range each layer's values take."""

    def __init__(self, images, batch=32):
        self.batches = iter([{"image": preprocess(images[i:i + batch])} for i in range(0, len(images), batch)])

    def get_next(self):
        return next(self.batches, None)


def make_session(path, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_predictor(path):
    session = make_session(path)
    return lambda x: session.run(None, {"image": x})[0]


def torch_predictor(model):
    def run(x):
        with torch.inference_mode():
            return model(torch.from_numpy(x)).numpy()
    return run


def measure(predict, images, labels, runs):
    preds = np.concatenate([predict(preprocess(images[i:i + 64])).argmax(1) for i in range(0, len(images), 64)])
    x = preprocess(images[:1])
    for _ in range(20):  # warm-up, not timed
        predict(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter(); predict(x); times.append((time.perf_counter() - t) * 1000)
    return {
        "test_macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "latency_ms_median": float(np.median(times)),
        "latency_ms_p95": float(np.percentile(times, 95)),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/resnet18.pt")
    p.add_argument("--calibration-images", type=int, default=256)
    p.add_argument("--runs", type=int, default=300)
    args = p.parse_args(argv)
    torch.set_num_threads(1)  # one thread for every backend, so the comparison is fair
    out = Path(args.checkpoint).parent
    fp32, int8 = out / "model_fp32.onnx", out / "model_int8.onnx"

    model, config = load_checkpoint(args.checkpoint)
    size = config["image_size"]
    torch.onnx.export(
        model, (torch.randn(2, 3, size, size),), str(fp32),
        input_names=["image"], output_names=["logits"], dynamo=True, external_data=False,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
    )

    # Calibrate on training images. Using test images would leak them into the model.
    train_images, _ = load_split("train", size, config["synthetic"])
    pick = np.random.default_rng(0).permutation(len(train_images))[:args.calibration_images]
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(fp32), str(prepared))
        quantize_static(
            str(prepared), str(int8), Calibration(train_images[pick]), quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True,
        )

    images, labels = load_split("test", size, config["synthetic"])
    results = {}
    for name, predict, path in [
        ("pytorch_fp32", torch_predictor(model), args.checkpoint),
        ("onnx_fp32", onnx_predictor(fp32), fp32),
        ("onnx_int8", onnx_predictor(int8), int8),
    ]:
        results[name] = measure(predict, images, labels, args.runs)
        results[name]["size_mb"] = Path(path).stat().st_size / 1e6
    print(f"\n{'':14}{'size MB':>9}{'median ms':>11}{'p95 ms':>9}{'macro-F1':>10}")
    for name, r in results.items():
        print(f"{name:14}{r['size_mb']:9.1f}{r['latency_ms_median']:11.2f}{r['latency_ms_p95']:9.2f}{r['test_macro_f1']:10.4f}")
    results["synthetic_data"] = config["synthetic"]
    (out / "benchmark.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
