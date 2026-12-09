from __future__ import annotations

import logging

import cv2
import numpy as np

from .config import MODELS_DIR, SegmentationCfg
from .skeleton import DRAW_CONNECTIONS

_EXTEND = [(13, 15), (14, 16), (25, 27), (26, 28)]

log = logging.getLogger("segmentation")

SELFIE_MODEL = MODELS_DIR / "selfie_segmenter.tflite"


class Segmenter:
    def __init__(self, cfg: SegmentationCfg):
        self.cfg = cfg
        self._seg = None
        self._prev: np.ndarray | None = None
        self._last_ts = -1
        self._tried = False
        if cfg.enabled and cfg.model == "selfie":
            self._load_selfie()

    def _load_selfie(self):
        self._tried = True
        if not SELFIE_MODEL.exists():
            log.warning("Falta %s; usando la máscara del modelo de pose", SELFIE_MODEL.name)
            self.cfg.model = "pose"
            return
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        opts = vision.ImageSegmenterOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(SELFIE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._mp = mp
        self._seg = vision.ImageSegmenter.create_from_options(opts)

    @property
    def needs_pose_mask(self) -> bool:
        return self.cfg.enabled and (self.cfg.model == "pose" or self._seg is None)

    def body_capsule(self, sw: int, sh: int, lm: np.ndarray, conf: np.ndarray) -> np.ndarray | None:
        P = lm[:, :2] * [sw, sh]
        ok = conf >= 0.3
        if not (ok[11] and ok[12] and ok[23] and ok[24]):
            return None
        torso = float(np.linalg.norm((P[11] + P[12]) / 2 - (P[23] + P[24]) / 2))
        if torso < 2:
            return None
        r = max(2, int(self.cfg.body_radius * torso))
        img = np.zeros((sh, sw), np.uint8)
        pi = lambda p: (int(p[0]), int(p[1]))
        torso_poly = np.array([pi(P[i]) for i in (11, 12, 24, 23)], np.int32)
        cv2.fillConvexPoly(img, torso_poly, 255)
        for a, b in DRAW_CONNECTIONS:
            if ok[a] and ok[b]:
                cv2.line(img, pi(P[a]), pi(P[b]), 255, 2 * r)
        for a, b in _EXTEND:
            if ok[a] and ok[b]:
                cv2.line(img, pi(P[b]), pi(P[b] + (P[b] - P[a]) * 0.4), 255, 2 * r)
        if ok[0]:
            cv2.circle(img, pi(P[0]), int(0.55 * torso), 255, -1)
        k = max(3, r | 1)
        return cv2.GaussianBlur(img, (0, 0), k / 2).astype(np.float32) / 255.0

    def compute(self, bgr: np.ndarray, ts_ms: int, pose_mask_prev: np.ndarray | None = None,
                body: tuple | None = None):
        if not self.cfg.enabled:
            return None
        if self._seg is None and not self._tried and self.cfg.model == "selfie":
            self._load_selfie()
        h, w = bgr.shape[:2]
        raw = None
        if self._seg is not None:
            small = cv2.resize(bgr, (256, max(1, int(256 * h / w))), interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            ts = max(ts_ms, self._last_ts + 1)
            self._last_ts = ts
            res = self._seg.segment_for_video(
                self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
            masks = res.confidence_masks
            if masks:
                m = masks[0].numpy_view().astype(np.float32)
                if m.ndim == 3:
                    m = m[..., 0]
                raw = (1.0 - m) if len(masks) > 1 else m
        elif pose_mask_prev is not None:
            raw = pose_mask_prev
        if raw is None:
            return None
        sw = 256
        sh = max(1, int(sw * h / w))
        m = cv2.resize(raw, (sw, sh), interpolation=cv2.INTER_LINEAR)
        t = self.cfg.threshold
        m = np.clip((m - (t - 0.15)) / 0.3, 0.0, 1.0)
        k = max(1, int(self.cfg.dilate_frac * max(sw, sh)))
        if k > 1:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            m = cv2.GaussianBlur(m, (0, 0), k / 3)
        if self._prev is not None and self._prev.shape == m.shape:
            m = cv2.addWeighted(m, 0.6, self._prev, 0.4, 0)
        self._prev = m
        if self.cfg.protect_body:
            cap = self.body_capsule(sw, sh, *body) if body is not None else None
            if cap is None:
                return None
            m = cv2.max(m, cap)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

    def apply(self, bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if mask is None or not self.cfg.apply_to_input:
            return bgr
        if float(mask[::8, ::8].mean()) < self.cfg.min_area:
            return bgr
        s = self.cfg.bg_suppression
        keep = cv2.merge([mask * s + (1.0 - s)] * 3)
        diff = cv2.subtract(bgr, (128, 128, 128, 0), dtype=cv2.CV_32F)
        return cv2.add(cv2.multiply(diff, keep), (128, 128, 128, 0), dtype=cv2.CV_8U)

    @staticmethod
    def sample(mask: np.ndarray | None, image_lm: np.ndarray) -> np.ndarray:
        if mask is None:
            return np.ones(len(image_lm), dtype=np.float32)
        h, w = mask.shape
        xs = np.clip((image_lm[:, 0] * w).astype(int), 0, w - 1)
        ys = np.clip((image_lm[:, 1] * h).astype(int), 0, h - 1)
        return mask[ys, xs]

    def close(self):
        if self._seg is not None:
            self._seg.close()
            self._seg = None
