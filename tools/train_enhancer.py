from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.config import RECORDINGS_DIR
from mocap.enhancer_mlp import DEFAULT_PATH, build_dataset, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--sigma", type=float, default=2.0, help="target smoothing (frames)")
    ap.add_argument("--force", action="store_true", help="save even if validation does not improve")
    a = ap.parse_args()
    files = [Path(f) if Path(f).exists() else RECORDINGS_DIR / f for f in a.files] or \
        sorted(RECORDINGS_DIR.glob("*.npz"))
    seqs = []
    for f in files:
        d = np.load(f)
        if "world_raw" in d.files and len(d["world_raw"]) > 20:
            seqs.append(d["world_raw"].astype(np.float64))
            print(f"  {f.name}: {len(d['world_raw'])} frames")
    if not seqs:
        sys.exit("No recordings with data (record a take from the panel first).")
    X, Y = build_dataset(seqs, window=a.window, sigma=a.sigma)
    n = len(X)
    idx = np.random.default_rng(0).permutation(n)
    val = idx[: max(1, n // 10)]
    tr = idx[max(1, n // 10):]
    print(f"Samples: {len(tr)} train / {len(val)} validation")
    model = train(X[tr], Y[tr], window=a.window, hidden=a.hidden, epochs=a.epochs)
    base = float((Y[val] ** 2).mean())
    pred, _ = model.forward(X[val])
    err = float(((pred - Y[val]) ** 2).mean())
    print(f"Validation: error without MLP={base:.6f}  with MLP={err:.6f}  (improvement {100 * (1 - err / base):.0f} %)")
    if err >= base * 0.95 and not a.force:
        print("Not enough improvement: NOT saved (record more varied minutes or use --force).")
        return
    model.save(DEFAULT_PATH)
    print("Saved:", DEFAULT_PATH, "(loaded on next run.py start)")


if __name__ == "__main__":
    main()
