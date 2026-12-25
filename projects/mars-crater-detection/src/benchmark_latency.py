"""Aynı karolarda PyTorch ve ONNX Runtime ileri geçiş süresini ölçer (batch 1, CPU).

Yalnızca ağın ileri geçişi ölçülür; karo okuma ve NMS dahil değildir. Her ayar için ısınma
turları atılır, biçimler dönüşümlü sırayla koşturulur (makinedeki anlık yavaşlama tek bir
biçime yazılmasın diye) ve medyan ile p95 raporlanır.

Örnek:
    python src/benchmark_latency.py --weights runs/crater/yolo11n_mc22_s7/weights/best.pt \
        --onnx runs/onnx/mc22_s7/fp32.onnx runs/onnx/mc22_s7/int8.onnx \
        --images data/processed_s7/yolo/test/images --threads 1 4 --out reports/onnx/latency.csv
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from export_onnx import preprocess


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True); p.add_argument("--onnx", nargs="+", required=True)
    p.add_argument("--images", required=True); p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--n", type=int, default=20, help="Karo sayısı"); p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    xs = [preprocess(f) for f in sorted(Path(a.images).glob("*.png"))[: a.n]]
    net = YOLO(a.weights).model.float().fuse().eval()

    def torch_run(x):
        with torch.inference_mode():
            net(torch.from_numpy(x))

    rows = []
    for t in a.threads:
        torch.set_num_threads(t)
        runs = {"pytorch_fp32": torch_run}
        for f in a.onnx:
            o = ort.SessionOptions(); o.intra_op_num_threads = t; o.inter_op_num_threads = 1
            s = ort.InferenceSession(f, o, providers=["CPUExecutionProvider"])
            runs["onnx_" + Path(f).stem] = lambda x, s=s: s.run(None, {"images": x})
        times = {k: [] for k in runs}
        for f in runs.values():
            for x in xs[:5]:
                f(x)
        for _ in range(a.rounds):
            for k, f in runs.items():
                for x in xs:
                    t0 = time.perf_counter(); f(x); times[k].append((time.perf_counter() - t0) * 1e3)
        base = np.median(times["pytorch_fp32"])
        for k, v in times.items():
            rows.append(dict(threads=t, model=k, median_ms=round(np.median(v), 1), p95_ms=round(np.percentile(v, 95), 1),
                             speedup=round(base / np.median(v), 2), n=len(v)))
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?") \
        if platform.system() == "Linux" else platform.processor()
    print(f"CPU: {cpu} | torch {torch.__version__} | onnxruntime {ort.__version__}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
