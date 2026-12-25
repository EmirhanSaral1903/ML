"""Eğitilmiş YOLO ağırlığını ONNX'e (FP32) ve statik INT8'e çevirir.

INT8 için kalibrasyon karoları yalnızca eğitim kümesinden alınır; doğrulama ve test
kümeleri kalibrasyona girmez.

Tespit başlığının sonundaki işlemler (kutu çözme + kutu/skor birleştirme) FP32 bırakılır.
Nedeni: çıktı tensöründe piksel koordinatları (0-640) ile skorlar (0-1) yan yanadır. Tek bir
INT8 ölçeği ikisine birden uygulanırsa adım ~2.5 olur ve bütün skorlar 0'a yuvarlanır.
`--quantize-head` bu durumu göstermek için başlığı da nicemler.

Örnek:
    python src/export_onnx.py --weights runs/crater/yolo11n_mc22_s7/weights/best.pt \
        --calib data/processed_s7/yolo/train/images --out runs/onnx/s7
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def preprocess(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return np.repeat(img[None, None].astype(np.float32) / 255.0, 3, axis=1)


def head_nodes(model) -> list[str]:
    """Son evrişimlerden sonra gelen bütün düğümler (kutu çözme, sigmoid, birleştirme)."""
    producer = {o: n for n in model.graph.node for o in n.output}
    todo, seen = [o.name for o in model.graph.output], {}
    while todo:
        n = producer.get(todo.pop())
        if n is None or n.name in seen or (n.op_type == "Conv" and "dfl" not in n.name):
            continue
        seen[n.name] = n
        todo += list(n.input)
    return list(seen)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--calib", required=True, help="Kalibrasyon karoları (eğitim kümesi)")
    p.add_argument("--n-calib", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", required=True)
    p.add_argument("--quantize-head", action="store_true")
    a = p.parse_args()

    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics import YOLO

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fp32 = out / "fp32.onnx"
    tmp = out / "tmp.pt"
    shutil.copy(a.weights, tmp)     # ultralytics çıktıyı ağırlığın yanına yazar
    shutil.move(YOLO(tmp).export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False), fp32)
    tmp.unlink()

    files = sorted(Path(a.calib).glob("*.png"))
    files = [files[i] for i in np.random.default_rng(0).permutation(len(files))[: a.n_calib]]

    class Reader(CalibrationDataReader):
        def __init__(self): self.it = iter(files)
        def get_next(self):
            f = next(self.it, None)
            return None if f is None else {"images": preprocess(f)}

    pre = out / "pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    m = onnx.load(pre)
    skip = [] if a.quantize_head else head_nodes(m)
    int8 = out / ("int8_full.onnx" if a.quantize_head else "int8.onnx")
    quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=skip)
    pre.unlink()
    # ultralytics, sınıf adı/stride gibi bilgileri ONNX metadata'sından okur
    src, dst = onnx.load(fp32), onnx.load(int8)
    del dst.metadata_props[:]; dst.metadata_props.extend(src.metadata_props); onnx.save(dst, int8)
    print(f"Kalibrasyon: {len(files)} eğitim karosu; FP32 bırakılan başlık düğümü: {len(skip)}")
    for f in (Path(a.weights), fp32, int8):
        print(f"{f.name:15s} {f.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
