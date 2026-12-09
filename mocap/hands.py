from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from .config import MODELS_DIR, HandsCfg
from .enhancer import OneEuro

log = logging.getLogger("hands")

HAND_MODEL = MODELS_DIR / "hand_landmarker.task"
CROP = 224
SIDES = ("Left", "Right")
POSE_IDX = {"Left": (13, 15, 17, 19, 21), "Right": (14, 16, 18, 20, 22)}


class HandResult:
    __slots__ = ("pts", "img", "score", "t")

    def __init__(self, pts, img, score, t):
        self.pts, self.img, self.score, self.t = pts, img, score, t


def hand_box(lm_px: np.ndarray, conf: np.ndarray, side: str):
    el, wr, pk, ix, th = POSE_IDX[side]
    if conf[wr] < 0.3 or conf[el] < 0.2:
        return None
    w, e = lm_px[wr], lm_px[el]
    forearm = float(np.linalg.norm(w - e))
    if forearm < 8:
        return None
    tips = (lm_px[pk] + lm_px[ix]) / 2
    u = tips - w
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 and conf[ix] > 0.3 else (w - e) / forearm
    c = w + u * 0.38 * forearm
    return float(c[0]), float(c[1]), max(1.35 * forearm, 40.0)


def crop_square(img: np.ndarray, cx, cy, side, out=CROP):
    s = out / side
    M = np.array([[s, 0, out / 2 - s * cx], [0, s, out / 2 - s * cy]], np.float32)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class HandTracker:
    def __init__(self, cfg: HandsCfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._job = None
        self._running = False
        self._thread = None
        self.results: dict = {s: None for s in SIDES}
        self.ms = 0.0
        self._filters = {s: OneEuro(min_cutoff=cfg.min_cutoff, beta=cfg.beta) for s in SIDES}
        self._last_t = {s: None for s in SIDES}
        self._lm = None
        self._ts = -1
        self.debug_image = None
        self.raw = False

    def start(self, threaded: bool = True):
        if not HAND_MODEL.exists():
            log.warning("Falta %s (python tools/download_assets.py): sin dedos", HAND_MODEL.name)
            return False
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4)
        self._mp = mp
        self._lm = vision.HandLandmarker.create_from_options(opts)
        if threaded:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="hands", daemon=True)
            self._thread.start()
        log.info("HandLandmarker listo (dedos)")
        return True

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=2)
        if self._lm:
            self._lm.close()
            self._lm = None

    def submit(self, full_bgr: np.ndarray, image_lm: np.ndarray, conf: np.ndarray, t: float):
        if not self._running:
            return
        with self._cond:
            self._job = (full_bgr, image_lm, conf, t)
            self._cond.notify()

    def process_now(self, full_bgr, image_lm, conf, t) -> dict:
        self._process(full_bgr, image_lm, conf, t)
        return {s: r for s, r in self.results.items() if r is not None and r.t == t}

    def latest(self, t_now: float, max_age: float = 0.25) -> dict:
        out = {}
        for s in SIDES:
            r = self.results[s]
            if r is not None and t_now - r.t <= max_age:
                out[s] = r
        return out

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
                log.exception("Fallo en el tracking de manos")
            self.ms = 0.8 * self.ms + 0.2 * (time.perf_counter() - t0) * 1000

    def _process(self, img, image_lm, conf, t):
        h, w = img.shape[:2]
        lm_px = image_lm[:, :2] * [w, h]
        boxes = {s: hand_box(lm_px, conf, s) for s in SIDES}
        if not any(boxes.values()):
            return
        tiles = []
        for s in SIDES:
            b = boxes[s]
            tiles.append(crop_square(img, *b) if b else np.full((CROP, CROP, 3), 114, np.uint8))
        comp = np.ascontiguousarray(cv2.cvtColor(np.hstack(tiles), cv2.COLOR_BGR2RGB))
        if self.cfg.debug:
            self.debug_image = np.hstack(tiles)
        ts = max(int(t * 1000), self._ts + 1)
        self._ts = ts
        res = self._lm.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=comp), ts)
        found = {}
        for i, lms in enumerate(res.hand_landmarks or []):
            px = np.array([[p.x, p.y] for p in lms])
            side_i = 0 if px[0, 0] < 0.5 else 1
            s = SIDES[side_i]
            b = boxes[s]
            if b is None:
                continue
            loc = px * [2 * CROP, CROP] - [side_i * CROP, 0]
            wr_crop = (lm_px[POSE_IDX[s][1]] - [b[0], b[1]]) * (CROP / b[2]) + CROP / 2
            if np.linalg.norm(loc[0] - wr_crop) > 0.45 * CROP:
                continue
            score = float(res.handedness[i][0].score) if res.handedness else 1.0
            wl = res.hand_world_landmarks[i]
            pts = np.array([[p.x, -p.y, -p.z] for p in wl], dtype=np.float64)
            img_pts = (loc - CROP / 2) * (b[2] / CROP) + [b[0], b[1]]
            prev = found.get(s)
            if prev is None or score > prev[2]:
                found[s] = (pts, img_pts / [w, h], score)
        for s in SIDES:
            if s in found:
                pts, ip, score = found[s]
                lt = self._last_t[s]
                dt = 1 / 30 if lt is None else max(1e-3, t - lt)
                if lt is None or t - lt > 0.3:
                    self._filters[s].reset()
                self._last_t[s] = t
                if not self.raw:
                    pts = self._filters[s](pts, dt)
                self.results[s] = HandResult(pts.copy(), ip, score, t)
