from __future__ import annotations

import logging

import numpy as np

from .config import MODELS_DIR

log = logging.getLogger("enhancer_mlp")
DEFAULT_PATH = MODELS_DIR / "enhancer_mlp.npz"


def _scale(frame: np.ndarray) -> float:
    sh = (frame[11] + frame[12]) / 2
    hp = (frame[23] + frame[24]) / 2
    return float(np.clip(np.linalg.norm(sh - hp), 0.2, 1.0))


def make_features(win: np.ndarray):
    last = win[-1]
    center = (last[23] + last[24]) / 2
    s = _scale(last)
    return ((win - center) / s).reshape(-1), center, s


class MLPEnhancer:
    def __init__(self, W1, b1, W2, b2, window: int):
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.window = int(window)

    def forward(self, X):
        h = np.maximum(X @ self.W1 + self.b1, 0.0)
        return h @ self.W2 + self.b2, h

    def apply(self, win: np.ndarray) -> np.ndarray:
        feat, _c, s = make_features(win)
        res, _ = self.forward(feat[None])
        return win[-1] + res.reshape(33, 3) * s

    def save(self, path=DEFAULT_PATH):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, window=self.window)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["W1"], d["b1"], d["W2"], d["b2"], int(d["window"]))

    @classmethod
    def init(cls, window=5, hidden=256, seed=0):
        rng = np.random.default_rng(seed)
        n_in, n_out = window * 99, 99
        W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, hidden))
        W2 = np.zeros((hidden, n_out))
        return cls(W1, np.zeros(hidden), W2, np.zeros(n_out), window)


def load_default():
    if DEFAULT_PATH.exists():
        try:
            m = MLPEnhancer.load(DEFAULT_PATH)
            log.info("Enhancer MLP cargado (ventana=%d)", m.window)
            return m
        except Exception as e:
            log.warning("No se pudo cargar %s: %s", DEFAULT_PATH, e)
    return None


def smooth_zero_phase(seq: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(seq, ((r, r), (0, 0), (0, 0)), mode="edge")
    out = np.empty_like(seq)
    for i in range(seq.shape[0]):
        out[i] = np.tensordot(k, pad[i:i + 2 * r + 1], axes=(0, 0))
    return out


def build_dataset(sequences: list[np.ndarray], window=5, sigma=2.0, augment=4, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for seq in sequences:
        if len(seq) < window + 8:
            continue
        target = smooth_zero_phase(seq, sigma)
        for _ in range(max(1, augment)):
            a = rng.uniform(-np.pi, np.pi)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            s_rot, t_rot = seq @ R.T, target @ R.T
            for t in range(window - 1, len(seq)):
                feat, c, s = make_features(s_rot[t - window + 1:t + 1])
                X.append(feat)
                Y.append(((t_rot[t] - s_rot[t]) / s).reshape(-1))
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


def train(X, Y, window=5, hidden=256, epochs=30, lr=1e-3, batch=256, seed=0, verbose=True):
    model = MLPEnhancer.init(window, hidden, seed)
    params = [model.W1, model.b1, model.W2, model.b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(seed)
    step = 0
    n = len(X)
    for ep in range(epochs):
        idx = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, batch):
            xb, yb = X[idx[i:i + batch]], Y[idx[i:i + batch]]
            pred, h = model.forward(xb)
            err = pred - yb
            tot += float((err ** 2).sum())
            g = 2 * err / len(xb)
            gW2 = h.T @ g
            gb2 = g.sum(0)
            gh = (g @ model.W2.T) * (h > 0)
            gW1 = xb.T @ gh
            gb1 = gh.sum(0)
            step += 1
            for j, gr in enumerate([gW1, gb1, gW2, gb2]):
                m[j] = 0.9 * m[j] + 0.1 * gr
                v[j] = 0.999 * v[j] + 0.001 * gr * gr
                mh = m[j] / (1 - 0.9 ** step)
                vh = v[j] / (1 - 0.999 ** step)
                params[j] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if verbose:
            print(f"época {ep + 1}/{epochs}  mse={tot / max(1, n * Y.shape[1]):.6f}")
    return model
