from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from .config import MODELS_DIR, FaceCfg
from .enhancer import OneEuro
from .hands import crop_square
from .skeleton import q_conj, q_from_matrix, q_mul, q_norm

log = logging.getLogger("face")

FACE_MODEL = MODELS_DIR / "face_landmarker.task"
CROP = 256
_HEAD_IDX = (0, 2, 5, 7, 8, 9, 10)


class FaceResult:
    __slots__ = ("q", "blend", "img", "t")

    def __init__(self, q, blend, img, t):
        self.q, self.blend, self.img, self.t = q, blend, img, t


def head_box(lm_px: np.ndarray, conf: np.ndarray):
    if conf[0] < 0.4:
        return None
    pts = lm_px[[i for i in _HEAD_IDX if conf[i] > 0.3]]
    c = pts.mean(axis=0)
    ears = float(np.linalg.norm(lm_px[7] - lm_px[8])) if min(conf[7], conf[8]) > 0.3 else 0.0
    sh = float(np.linalg.norm(lm_px[11] - lm_px[12])) if min(conf[11], conf[12]) > 0.3 else 0.0
    side = max(2.2 * ears, 0.75 * sh, 48.0)
    return float(c[0]), float(c[1] - 0.05 * side), side


class FaceTracker:
    def __init__(self, cfg: FaceCfg):
        self.cfg = cfg
        self._cond = threading.Condition()
        self._job = None
        self._running = False
        self._thread = None
        self.result: FaceResult | None = None
        self.ms = 0.0
        self._ts = -1
        self._q_prev = None
        self._euro_q = OneEuro(min_cutoff=cfg.min_cutoff, beta=cfg.beta)
        self._euro_b = OneEuro(min_cutoff=2.0, beta=1.5)
        self._last_t = None
        self.names: list[str] = []
        self.raw = False

    def start(self, threaded: bool = True) -> bool:
        if not FACE_MODEL.exists():
            log.warning("Falta %s (python tools/download_assets.py): cabeza solo con BlazePose",
                        FACE_MODEL.name)
            return False
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(FACE_MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        if threaded:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="face", daemon=True)
            self._thread.start()
        log.info("FaceLandmarker listo (cabeza + expresiones)")
        return True

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=2)
        if getattr(self, "_lm", None):
            self._lm.close()
            self._lm = None

    def submit(self, full_bgr, image_lm, conf, t):
        if not self._running:
            return
        with self._cond:
            self._job = (full_bgr, image_lm, conf, t)
            self._cond.notify()

    def process_now(self, full_bgr, image_lm, conf, t) -> FaceResult | None:
        self._process(full_bgr, image_lm, conf, t)
        r = self.result
        return r if r is not None and r.t == t else None

    def latest(self, t_now: float, max_age: float = 0.25) -> FaceResult | None:
        r = self.result
        return r if r is not None and t_now - r.t <= max_age else None

    def _run(self):
        while self._running:
            with self._cond:
                while self._running and self._job is None:
                    self._cond.wait(0.5)
                job, self._job = self._job, None
            if job is None:
                continue
            t0 = time.perf_counter()
            try:
                self._process(*job)
            except Exception:
                log.exception("Fallo en el tracking de cara")
            self.ms = 0.8 * self.ms + 0.2 * (time.perf_counter() - t0) * 1000

    def _process(self, img, image_lm, conf, t):
        h, w = img.shape[:2]
        lm_px = image_lm[:, :2] * [w, h]
        box = head_box(lm_px, conf)
        if box is None:
            return
        tile = crop_square(img, *box, out=CROP)
        rgb = np.ascontiguousarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
        ts = max(int(t * 1000), self._ts + 1)
        self._ts = ts
        res = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks or not res.facial_transformation_matrixes:
            return
        M = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        R = _view_correction(box[0], box[1], w, h, self.cfg.camera_hfov_deg) @ R
        q = q_from_matrix(R)
        if self._q_prev is not None and np.dot(q, self._q_prev) < 0:
            q = -q
        lt = self._last_t
        dt = 1 / 30 if lt is None else max(1e-3, t - lt)
        if lt is None or t - lt > 0.3:
            self._euro_q.reset()
            self._euro_b.reset()
        self._last_t = t
        if not self.raw:
            q = q_norm(self._euro_q(q, dt))
        self._q_prev = q
        blend = {}
        if res.face_blendshapes:
            cats = res.face_blendshapes[0]
            vals = np.array([c.score for c in cats], dtype=np.float64)
            if len(self.names) != len(cats):
                self.names = [c.category_name for c in cats]
            vals = np.clip(vals if self.raw else self._euro_b(vals, dt), 0.0, 1.0)
            blend = {n: float(v) for n, v in zip(self.names, vals) if n != "_neutral"}
        pts = np.array([[p.x, p.y] for p in res.face_landmarks[0][::8]])
        img_pts = (pts * CROP - CROP / 2) * (box[2] / CROP) + [box[0], box[1]]
        self.result = FaceResult(q, blend, img_pts / [w, h], t)


def _view_correction(cx, cy, w, h, hfov_deg):
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    ray = np.array([(cx - w / 2) / f, -(cy - h / 2) / f, -1.0])
    ray /= np.linalg.norm(ray)
    fwd = np.array([0, 0, -1.0])
    c = np.cross(fwd, ray)
    s, d = np.linalg.norm(c), float(np.dot(fwd, ray))
    if s < 1e-9:
        return np.eye(3)
    k = c / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = np.arctan2(s, d)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def mirror_blend(blend: dict) -> dict:
    out = {}
    for k, v in blend.items():
        if k.endswith("Left"):
            k = k[:-4] + "Right"
        elif k.endswith("Right"):
            k = k[:-5] + "Left"
        out[k] = v
    return out


def q_relative(a, b):
    return q_mul(a, q_conj(b))
