"""Ağ erişimi olmadan uçtan uca test için sentetik sahalar (build_dataset.py ile aynı dosya biçimi)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo import block_mean, slope_deg

KEEP = 16


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=12)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0); rows = []
    for i in range(a.n):
        h, w = 112, 104
        n = lambda s, amp: gaussian_filter(rng.normal(size=((h + 2 * KEEP) * 4, (w + 2 * KEEP) * 4)), s) * s * amp
        z5 = n(40, 60) + n(6, 20)                                 # 5 m ızgarada arazi
        dem = gaussian_filter(block_mean(z5), 1.0) + rng.normal(0, 0.5, (h + 2 * KEEP, w + 2 * KEEP))
        gy, gx = np.gradient(block_mean(z5))
        s5 = slope_deg(z5, 5, 5)[KEEP * 4:-KEEP * 4, KEEP * 4:-KEEP * 4]
        valid = np.ones((h, w), bool); valid[:6] = False
        name = f"SYN_{i:02d}"
        meta = dict(site=name, lat=0.0, lon=float(i * 10), res=20.0, status="ok",
                    shift_n_m=float(20 * (i % 5 - 2)), shift_e_m=40.0)
        np.savez_compressed(out / f"{name}.npz", meta=json.dumps(meta), dem=dem.astype("float32"),
                            ortho=(0.15 + 0.004 * gx + rng.normal(0, 0.002, gx.shape)).astype("float32"), valid=valid,
                            slope5=block_mean(s5).astype("float32"),
                            **{f"frac{d}": (block_mean((s5 > d).astype(float)) * 16).astype("float32") for d in (10, 15, 20, 25)})
        rows.append(dict(meta, n_cells=int(valid.sum())))
    pd.DataFrame(rows).to_csv(out.parent / "sites.csv", index=False)


if __name__ == "__main__":
    main()
