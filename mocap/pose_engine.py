from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .config import MODELS_DIR, EnhancerCfg, PoseCfg
from .enhancer import PoseEnhancer
from .skeleton import N_LM

log = logging.getLogger("pose")


@dataclass
class PoseResult:
    image_lm: np.ndarray
    world_raw: np.ndarray
    world: np.ndarray
    conf: np.ndarray
    conf_raw: np.ndarray
    mask: np.ndarray | None
    t: float


def model_path(name: str):
    return MODELS_DIR / f"pose_landmarker_{name}.task"


class PoseEngine:
    def __init__(self, cfg: PoseCfg, enh_cfg: EnhancerCfg, want_mask: bool = False):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self.cfg = cfg
        self._mp = mp
        path = model_path(cfg.model)
        if not path.exists():
            raise FileNotFoundError(f"Falta {path}. Ejecuta: python tools/download_assets.py")
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=cfg.min_detection_conf,
            min_pose_presence_confidence=cfg.min_presence_conf,
            min_tracking_confidence=cfg.min_tracking_conf,
            output_segmentation_masks=want_mask,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.enhancer = PoseEnhancer(enh_cfg)
        self._last_ts = -1
        log.info("PoseLandmarker '%s' listo", cfg.model)

    def detect(self, bgr: np.ndarray, ts_ms: int):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ts = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts
        res = self.landmarker.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.pose_landmarks:
            return None
        lms = res.pose_landmarks[0]
        wls = res.pose_world_landmarks[0]
        img = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float64)
        vis = np.array([l.visibility if l.visibility is not None else 1.0 for l in lms])
        world = np.array([[w.x, -w.y, -w.z] for w in wls], dtype=np.float64)
        mask = None
        if res.segmentation_masks:
            mask = res.segmentation_masks[0].numpy_view().astype(np.float32)
            if mask.ndim == 3:
                mask = mask[..., 0]
        out = (img[:, 0] < -0.02) | (img[:, 0] > 1.02) | (img[:, 1] < -0.02) | (img[:, 1] > 1.02)
        vis = np.where(out, 0.0, vis)
        return img, world, vis, mask

    def process(self, bgr: np.ndarray, ts_ms: int, t: float,
                mask_sampler=None) -> PoseResult | None:
        det = self.detect(bgr, ts_ms)
        if det is None:
            return None
        img, world, vis, mask = det
        conf = vis.copy()
        if mask_sampler is not None:
            inside = mask_sampler(img)
            conf = conf * np.where(inside > 0.3, 1.0, 0.5)
        world_e, conf_e = self.enhancer.process(world, conf, t)
        if self.cfg.mirror:
            from .skeleton import MIRROR_PERM
            world_e = world_e[MIRROR_PERM] * np.array([-1.0, 1, 1])
            conf_e = conf_e[MIRROR_PERM]
        return PoseResult(img, world, world_e, conf_e, vis, mask, t)

    def close(self):
        self.landmarker.close()


assert N_LM == 33
