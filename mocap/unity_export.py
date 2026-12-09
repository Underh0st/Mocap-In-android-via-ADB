from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .export import load_session, resample
from .skeleton import BONE_NAMES, BONES

FORMAT = "mocap-adb-clip"


def _full_rotations(rot: np.ndarray, bones: list[str]) -> np.ndarray:
    idx = {b: i for i, b in enumerate(bones)}
    out = np.zeros((rot.shape[0], len(BONE_NAMES), 4))
    col = {}
    for name, parent, _ in BONES:
        if name in idx:
            col[name] = rot[:, idx[name]]
        elif parent:
            col[name] = col[parent]
        else:
            col[name] = np.tile([0.0, 0, 0, 1], (rot.shape[0], 1))
    for j, b in enumerate(BONE_NAMES):
        out[:, j] = col[b]
    return out


def _resample_linear(t: np.ndarray, x: np.ndarray, fps: float, n: int) -> np.ndarray:
    tt = np.arange(n) / fps
    t = t - t[0]
    out = np.zeros((n, x.shape[1]))
    for j in range(x.shape[1]):
        v = x[:, j]
        ok = ~np.isnan(v)
        if ok.sum() >= 2:
            out[:, j] = np.interp(tt, t[ok], v[ok], left=0.0, right=0.0)
    return np.clip(out, 0.0, 1.0)


def clip_payload(session: dict, fps: float | None = None) -> dict:
    t = np.asarray(session["t"], dtype=np.float64)
    bones = [str(b) for b in session["bones"]] if "bones" in session else BONE_NAMES
    if fps is None:
        dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 30
        fps = float(np.clip(round(1.0 / max(dt, 1e-3)), 1, 120))
    rot = _full_rotations(np.asarray(session["rot"]), bones)
    root, rq = resample(t, np.asarray(session["root"]), rot, fps)
    n = len(root)
    names = [str(x) for x in session.get("face_names", [])]
    face = session.get("face")
    face_r = np.zeros((n, 0))
    if names and face is not None and np.asarray(face).shape[1] == len(names):
        face_r = _resample_linear(t, np.asarray(face, dtype=np.float64), fps, n)
    return {
        "format": FORMAT, "version": 1, "fps": float(fps), "frameCount": int(n),
        "space": "right-handed, Y up, character faces +Z, left = +X, metres",
        "bones": list(BONE_NAMES),
        "root": np.round(root, 5).reshape(-1).tolist(),
        "rotations": np.round(rq, 5).reshape(-1).tolist(),
        "faceNames": names,
        "face": np.round(face_r, 4).reshape(-1).tolist(),
    }


def write_unity_clip(npz, out: Path | None = None, fps: float | None = None) -> Path:
    npz = Path(npz)
    data = load_session(npz)
    payload = clip_payload(data, fps)
    out = Path(out) if out else npz.with_suffix(".mocap.json")
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out
