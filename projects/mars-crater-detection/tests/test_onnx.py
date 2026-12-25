"""ONNX yolunun sınaması: rastgele ağırlıklı YOLO11n -> FP32 ve INT8; eğitim ağırlığı gerekmez."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    from ultralytics import YOLO
    d = tmp_path_factory.mktemp("onnx"); rng = np.random.default_rng(0)
    (d / "calib").mkdir()
    for i in range(4):
        cv2.imwrite(str(d / "calib" / f"{i}.png"), rng.integers(0, 255, (320, 320), np.uint8))
    m = YOLO("yolo11n.yaml"); m.save(d / "w.pt")
    for extra in ([], ["--quantize-head"]):
        subprocess.run([sys.executable, SRC / "export_onnx.py", "--weights", d / "w.pt", "--calib", d / "calib",
                        "--n-calib", "4", "--imgsz", "320", "--out", d, *extra], check=True)
    return d


def run(path, x):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]


def test_fp32_matches_pytorch(models):
    import torch
    from export_onnx import preprocess
    from ultralytics import YOLO
    x = preprocess(models / "calib" / "0.png")
    with torch.inference_mode():
        y = YOLO(models / "w.pt").model.float().eval()(torch.from_numpy(x))[0].numpy()
    o = run(models / "fp32.onnx", x)
    assert o.shape == y.shape and np.abs(o[:, :4] - y[:, :4]).max() < 0.05 and np.abs(o[:, 4:] - y[:, 4:]).max() < 1e-3


def test_int8_keeps_scores(models):
    from export_onnx import preprocess
    x = preprocess(models / "calib" / "0.png")
    assert (models / "int8.onnx").stat().st_size < 0.4 * (models / "fp32.onnx").stat().st_size
    assert (run(models / "int8.onnx", x)[:, 4:] > 0).all()
    # Başlık da nicemlenirse kutu (0-640) ve skor (0-1) aynı ölçeği paylaşır; skorların hepsi 0 olur
    assert (run(models / "int8_full.onnx", x)[:, 4:] == 0).all()
