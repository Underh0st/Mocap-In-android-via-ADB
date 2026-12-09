from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import RECORDINGS_DIR
from .retarget import local_rotations
from .skeleton import BONE_NAMES, BONES, END_SITES, REST_JOINTS, euler_zxy_deg

ROT_ORDER = BONE_NAMES


class SessionRecorder:
    def __init__(self):
        self.active = False
        self.reset()

    def reset(self):
        self.t, self.root, self.rot, self.quality = [], [], [], []
        self.world_raw, self.world, self.conf, self.image_lm = [], [], [], []
        self.hands = []
        self.face, self.face_names = [], []

    def start(self):
        self.reset()
        self.active = True
        self.t0 = time.time()

    def add(self, pose, frame, hands: dict | None = None, face=None):
        if not self.active:
            return
        self.t.append(frame.t)
        self.root.append(frame.root.copy())
        self.rot.append(np.stack([frame.rotations[b] for b in ROT_ORDER]))
        self.quality.append(frame.quality)
        self.world_raw.append(pose.world_raw)
        self.world.append(pose.world)
        self.conf.append(pose.conf)
        self.image_lm.append(pose.image_lm)
        hh = np.full((2, 21, 3), np.nan)
        for k, s in enumerate(("Left", "Right")):
            if hands and s in hands:
                hh[k] = hands[s].pts
        self.hands.append(hh)
        blend = getattr(face, "blend", None) or {}
        if blend and not self.face_names:
            self.face_names = list(blend)
        self.face.append([blend.get(n, np.nan) for n in self.face_names] if blend else None)

    @property
    def n(self) -> int:
        return len(self.t)

    def stop(self, name: str | None = None, fps: float = 30.0, scale: float = 100.0):
        self.active = False
        if self.n < 2:
            return None, None
        name = name or time.strftime("take_%Y%m%d_%H%M%S")
        npz = RECORDINGS_DIR / f"{name}.npz"
        nf = len(self.face_names)
        face = np.array([f if f is not None and len(f) == nf else [np.nan] * nf for f in self.face])             if nf else np.zeros((self.n, 0))
        np.savez_compressed(
            npz, face=face, face_names=np.array(self.face_names), t=np.array(self.t), root=np.array(self.root), rot=np.array(self.rot),
            quality=np.array(self.quality), world_raw=np.array(self.world_raw),
            world=np.array(self.world), conf=np.array(self.conf),
            image_lm=np.array(self.image_lm), hands=np.array(self.hands), bones=np.array(ROT_ORDER))
        bvh = RECORDINGS_DIR / f"{name}.bvh"
        write_bvh(bvh, np.array(self.t), np.array(self.root), np.array(self.rot), fps, scale)
        return npz, bvh


def load_session(path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def resample(t: np.ndarray, root: np.ndarray, rot: np.ndarray, fps: float):
    t = t - t[0]
    n = max(2, int(np.floor(t[-1] * fps)) + 1)
    tt = np.arange(n) / fps
    idx = np.clip(np.searchsorted(t, tt, side="right") - 1, 0, len(t) - 2)
    a = np.clip((tt - t[idx]) / np.maximum(t[idx + 1] - t[idx], 1e-6), 0, 1)
    root_o = root[idx] * (1 - a)[:, None] + root[idx + 1] * a[:, None]
    q0, q1 = rot[idx], rot[idx + 1].copy()
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    rq = q0 * (1 - a)[:, None, None] + q1 * a[:, None, None]
    rq /= np.linalg.norm(rq, axis=-1, keepdims=True)
    return root_o, rq


def write_bvh(path: Path, t, root, rot, fps=30.0, scale=100.0, bones=None):
    root_r, rot_r = resample(t, root, rot, fps)
    children = {b: [] for b in BONE_NAMES}
    for name, parent, _ in BONES:
        if parent:
            children[parent].append(name)
    ends = {b: e for e, b in END_SITES.items()}
    lines = ["HIERARCHY"]

    def fmt(v):
        return " ".join(f"{c * scale:.4f}" for c in v)

    def emit(b, depth):
        ind = "\t" * depth
        parent = dict((n, p) for n, p, _ in BONES)[b]
        if parent is None:
            lines.append(f"{ind}ROOT {b}")
            lines.append(f"{ind}{{")
            lines.append(f"{ind}\tOFFSET 0.0000 0.0000 0.0000")
            lines.append(f"{ind}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{ind}JOINT {b}")
            lines.append(f"{ind}{{")
            lines.append(f"{ind}\tOFFSET {fmt(REST_JOINTS[b] - REST_JOINTS[parent])}")
            lines.append(f"{ind}\tCHANNELS 3 Zrotation Xrotation Yrotation")
        for c in children[b]:
            emit(c, depth + 1)
        if not children[b] and b in ends:
            lines.append(f"{ind}\tEnd Site")
            lines.append(f"{ind}\t{{")
            lines.append(f"{ind}\t\tOFFSET {fmt(REST_JOINTS[ends[b]] - REST_JOINTS[b])}")
            lines.append(f"{ind}\t}}")
        lines.append(f"{ind}}}")

    emit("Hips", 0)
    order = []

    def walk(b):
        order.append(b)
        for c in children[b]:
            walk(c)
    walk("Hips")

    n = len(root_r)
    lines += ["MOTION", f"Frames: {n}", f"Frame Time: {1.0 / fps:.6f}"]
    prev = {}
    cols = list(bones) if bones is not None else ROT_ORDER
    bone_idx = {b: i for i, b in enumerate(cols)}
    parent_of = {n: p for n, p, _ in BONES}
    for f in range(n):
        D = {}
        for b, _p, _t in BONES:
            D[b] = rot_r[f, bone_idx[b]] if b in bone_idx else D[_p]
        L = local_rotations(D)
        vals = [fmt(root_r[f])]
        for b in order:
            e = euler_zxy_deg(L[b])
            if b in prev:
                e = prev[b] + (e - prev[b] + 180.0) % 360.0 - 180.0
            prev[b] = e
            vals.append(f"{e[0]:.4f} {e[1]:.4f} {e[2]:.4f}")
        lines.append(" ".join(vals))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
