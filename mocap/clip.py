from __future__ import annotations

import copy
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .config import RECORDINGS_DIR, ClipCfg, Config
from .enhancer import OneEuro, PoseEnhancer
from .export import SessionRecorder
from .pose_engine import PoseEngine, PoseResult, model_path
from .retarget import Calibration, Retargeter, tpose_check
from .segmentation import Segmenter
from .skeleton import LIMB_BONES, MIRROR_PERM, N_LM, normalize, q_between

log = logging.getLogger("clip")

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".3gp", ".mts", ".m2ts", ".wmv",
              ".mpg", ".mpeg", ".flv", ".ts"}
SIDES = ("Left", "Right")
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Cancelled(Exception):
    pass


def rotate_image(img: np.ndarray, deg: int) -> np.ndarray:
    r = _ROT.get(int(deg) % 360)
    return img if r is None else cv2.rotate(img, r)


class VideoReader:
    def __init__(self, path):
        import av
        self.path = str(path)
        self._av = av
        self.container = av.open(self.path)
        if not self.container.streams.video:
            raise ValueError("El archivo no tiene pista de vídeo")
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        rate = self.stream.average_rate or self.stream.guessed_rate or 30
        self.fps = float(rate) if float(rate) > 0 else 30.0
        if self.stream.duration and self.stream.time_base:
            self.duration = float(self.stream.duration * self.stream.time_base)
        elif self.container.duration:
            self.duration = self.container.duration / 1e6
        else:
            self.duration = 0.0
        self.frames = int(self.stream.frames or 0) or int(round(self.duration * self.fps))
        cc = self.stream.codec_context
        self.width, self.height = int(cc.width), int(cc.height)
        self.meta_rotation = 0

    @staticmethod
    def _frame_rotation(frame) -> int:
        try:
            r = float(frame.rotation or 0)
        except Exception:
            return 0
        return int(round(-r / 90.0)) % 4 * 90

    def __iter__(self):
        idx = 0
        last_t = -1e9
        for frame in self.container.decode(self.stream):
            t = float(frame.time) if frame.time is not None else idx / self.fps
            if t <= last_t:
                t = last_t + 1.0 / self.fps
            last_t = t
            img = frame.to_ndarray(format="bgr24")
            rot = self._frame_rotation(frame)
            self.meta_rotation = rot
            yield t, rotate_image(img, rot)
            idx += 1

    def sample(self, n: int):
        out = []
        dur = self.duration or (self.frames / self.fps if self.frames else 0)
        if dur <= 0:
            return out
        tb = self.stream.time_base
        for k in range(n):
            ts = dur * (k + 0.5) / n
            try:
                self.container.seek(int(ts / tb), stream=self.stream, backward=True)
                for frame in self.container.decode(self.stream):
                    if frame.time is None or frame.time >= ts - 1e-3:
                        img = rotate_image(frame.to_ndarray(format="bgr24"), self._frame_rotation(frame))
                        out.append(img)
                        break
            except Exception:
                break
        self.container.seek(0, stream=self.stream)
        return out

    def close(self):
        self.container.close()


def probe(path) -> dict:
    r = VideoReader(path)
    try:
        return {"fps": round(r.fps, 3), "frames": r.frames, "duration": round(r.duration, 3),
                "width": r.width, "height": r.height}
    finally:
        r.close()


def torso_rotation(image_lm: np.ndarray, conf: np.ndarray, w: int, h: int) -> int | None:
    if min(conf[11], conf[12], conf[23], conf[24]) < 0.5:
        return None
    lm = image_lm[:, :2] * [w, h]
    v = (lm[11] + lm[12]) / 2 - (lm[23] + lm[24]) / 2
    ang = float(np.degrees(np.arctan2(v[0], -v[1]))) % 360
    b = int(round(ang / 90.0)) % 4 * 90
    if abs((ang - b + 180) % 360 - 180) > 35:
        return None
    return (360 - b) % 360


def detect_orientation(images: list, model: str = "full") -> int:
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    path = model_path(model)
    if not path.exists():
        path = model_path("full")
    opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(path)),
                                        running_mode=vision.RunningMode.IMAGE, num_poses=1,
                                        min_pose_detection_confidence=0.4)
    votes = {0: 0, 90: 0, 180: 0, 270: 0}
    with vision.PoseLandmarker.create_from_options(opts) as lmk:
        for base in (0, 90, 270, 180):
            for img in images:
                im = rotate_image(img, base)
                s = 640 / max(im.shape[:2])
                if s < 1:
                    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
                rgb = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not res.pose_landmarks:
                    continue
                lms = res.pose_landmarks[0]
                lm = np.array([[p.x, p.y, p.z] for p in lms])
                vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in lms])
                r = torso_rotation(lm, vis, im.shape[1], im.shape[0])
                if r is not None:
                    votes[(base + r) % 360] += 1
            if sum(votes.values()) >= max(2, len(images) // 3):
                break
    best = max(votes, key=votes.get)
    return best if votes[best] > 0 else 0


def unflip(det):
    img, world, vis, mask = det
    img = img[MIRROR_PERM].copy()
    img[:, 0] = 1.0 - img[:, 0]
    world = world[MIRROR_PERM] * np.array([-1.0, 1.0, 1.0])
    return img, world, vis[MIRROR_PERM].copy(), None if mask is None else mask[:, ::-1].copy()


def fuse(dets: list, max_dev: float = 0.25):
    dets = [d for d in dets if d is not None]
    if not dets:
        return None
    if len(dets) == 1:
        return dets[0]
    imgs = np.stack([d[0] for d in dets])
    worlds = np.stack([d[1] for d in dets])
    viss = np.stack([d[2] for d in dets])
    ref = np.median(imgs[:, :, :2], axis=0)
    torso = np.linalg.norm((ref[11] + ref[12]) / 2 - (ref[23] + ref[24]) / 2) + 1e-6
    dev = np.linalg.norm(imgs[:, :, :2] - ref[None], axis=-1) / torso
    w = np.where(dev < max_dev, np.clip(viss, 0.05, 1.0), 0.0)
    best = np.argmin(dev, axis=0)
    lone = w.sum(axis=0) <= 0
    w[best[lone], np.flatnonzero(lone)] = 1.0
    k = w / w.sum(axis=0, keepdims=True)
    img = (imgs * k[..., None]).sum(axis=0)
    world = (worlds * k[..., None]).sum(axis=0)
    vis = (viss * k).sum(axis=0)
    return img, world, vis, dets[0][3]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def fill_gaps(x: np.ndarray, ok: np.ndarray, t: np.ndarray, max_gap: float):
    x = x.copy()
    filled = np.zeros(ok.shape, bool)
    T = len(t)
    flat_x = x.reshape(T, -1, x.shape[-1]) if x.ndim > 2 else x.reshape(T, 1, -1)
    flat_ok = ok.reshape(T, -1) if ok.ndim > 1 else ok.reshape(T, 1)
    flat_f = filled.reshape(flat_ok.shape)
    for j in range(flat_ok.shape[1]):
        good = np.flatnonzero(flat_ok[:, j])
        if len(good) < 2:
            continue
        for a, b in zip(good[:-1], good[1:]):
            if b - a < 2 or t[b] - t[a] > max_gap:
                continue
            idx = np.arange(a + 1, b)
            w = ((t[idx] - t[a]) / (t[b] - t[a]))[:, None]
            flat_x[idx, j] = flat_x[a, j] * (1 - w) + flat_x[b, j] * w
            flat_f[idx, j] = True
    return flat_x.reshape(x.shape), filled


def smooth_track(x: np.ndarray, t: np.ndarray, min_cutoff: float, beta: float,
                 d_cutoff: float = 1.0) -> np.ndarray:
    if len(x) < 3:
        return x.copy()
    fwd = np.empty_like(x)
    f = OneEuro(min_cutoff, beta, d_cutoff)
    for i in range(len(x)):
        dt = 1 / 30 if i == 0 else max(1e-3, t[i] - t[i - 1])
        fwd[i] = f(x[i], dt)
    out = np.empty_like(x)
    f = OneEuro(min_cutoff, beta, d_cutoff)
    for i in range(len(x) - 1, -1, -1):
        dt = 1 / 30 if i == len(x) - 1 else max(1e-3, t[i + 1] - t[i])
        out[i] = f(fwd[i], dt)
    return out


def smooth_segments(x: np.ndarray, t: np.ndarray, valid: np.ndarray, min_cutoff: float,
                    beta: float) -> np.ndarray:
    out = x.copy()
    for a, b in runs(valid):
        out[a:b] = smooth_track(x[a:b], t[a:b], min_cutoff, beta)
    return out


def smooth_quats(q: np.ndarray, t: np.ndarray, valid: np.ndarray, min_cutoff: float,
                 beta: float) -> np.ndarray:
    q = q.copy()
    for a, b in runs(valid):
        for i in range(a + 1, b):
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        seg = smooth_track(q[a:b], t[a:b], min_cutoff, beta)
        q[a:b] = seg / np.linalg.norm(seg, axis=-1, keepdims=True)
    return q


def median_bone_lengths(world: np.ndarray, conf: np.ndarray, valid: np.ndarray) -> dict:
    out = {}
    for p, c in LIMB_BONES:
        sel = valid & (conf[:, p] > 0.8) & (conf[:, c] > 0.8)
        if sel.sum() < 5:
            sel = valid & (conf[:, p] > 0.5) & (conf[:, c] > 0.5)
        if sel.sum() >= 5:
            out[(p, c)] = float(np.median(np.linalg.norm(world[sel, c] - world[sel, p], axis=-1)))
    return out


def estimate_calibration(world: np.ndarray, conf: np.ndarray, valid: np.ndarray,
                         lengths: dict) -> Calibration:
    cal = Calibration()
    sel = valid & (conf[:, [11, 12, 23, 24]].min(axis=1) > 0.6)
    if sel.sum() >= 5:
        W = world[sel]
        up = (W[:, 11] + W[:, 12]) / 2 - (W[:, 23] + W[:, 24]) / 2
        up = up / np.linalg.norm(up, axis=-1, keepdims=True)
        upright = up[:, 1] > np.cos(np.radians(35))
        if upright.sum() >= 5:
            m = normalize(np.median(up[upright], axis=0))
            if np.degrees(np.arccos(np.clip(m[1], -1, 1))) < 25:
                cal.G = q_between(m, np.array([0.0, 1.0, 0.0]))
    cal.limb_lengths = dict(lengths)
    legs = []
    for a, b, c in ((23, 25, 27), (24, 26, 28)):
        if (a, b) in lengths and (b, c) in lengths:
            legs.append(lengths[(a, b)] + lengths[(b, c)])
    torso = None
    if sel.sum() >= 5:
        W = world[sel]
        torso = float(np.median(np.linalg.norm((W[:, 11] + W[:, 12]) / 2 - (W[:, 23] + W[:, 24]) / 2,
                                               axis=-1)))
    if legs:
        cal.leg_len_user = float(np.mean(legs))
    elif torso:
        cal.leg_len_user = 1.55 * torso
    if torso:
        cal.height_est = float(cal.leg_len_user + torso + 0.33)
    return cal


def find_tpose(world: np.ndarray, conf: np.ndarray, valid: np.ndarray, min_len: int = 10):
    ok = np.array([bool(v) and tpose_check(world[i], conf[i]) is None for i, v in enumerate(valid)])
    best = max(runs(ok), key=lambda r: r[1] - r[0], default=None)
    if best is None or best[1] - best[0] < min_len:
        return None
    a, b = best
    pad = min(3, (b - a) // 4)
    idx = np.arange(a + pad, b - pad)
    return idx[:60]


@dataclass
class ClipData:
    t: np.ndarray
    valid: np.ndarray
    image_lm: np.ndarray
    world: np.ndarray
    vis: np.ndarray
    conf: np.ndarray
    hands: np.ndarray
    face_q: np.ndarray
    face_blend: np.ndarray
    face_names: list = field(default_factory=list)
    aspect: float = 16 / 9
    fps: float = 30.0
    rotation: int = 0
    size: tuple = (0, 0)


@dataclass
class ClipResult:
    name: str
    npz: Path
    bvh: Path
    unity: Path | None
    fbx: Path | None
    frames: int
    detected: float
    duration: float
    fps: float
    calibration: str
    rotation: int
    seconds: float
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"name": self.name, "npz": self.npz.name, "bvh": self.bvh.name,
                "unity": self.unity.name if self.unity else None,
                "fbx": self.fbx.name if self.fbx else None, "frames": self.frames,
                "detected": round(self.detected, 3), "duration": round(self.duration, 2),
                "fps": round(self.fps, 2), "calibration": self.calibration,
                "rotation": self.rotation, "seconds": round(self.seconds, 1),
                "warnings": self.warnings}


class ClipProcessor:
    def __init__(self, cfg: Config, on_progress=None, on_preview=None, on_pose=None):
        self.cfg = cfg
        self.ccfg: ClipCfg = cfg.clip
        self.on_progress = on_progress
        self.on_preview = on_preview
        self.on_pose = on_pose
        self.cancel_event = threading.Event()
        self.progress = {"phase": "idle", "done": 0, "total": 0, "fps": 0.0, "eta": None, "message": ""}

    def cancel(self):
        self.cancel_event.set()

    def _report(self, **kw):
        self.progress.update(kw)
        if self.on_progress:
            self.on_progress(dict(self.progress))

    def _check(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def run(self, path, name: str | None = None) -> ClipResult:
        t_start = time.perf_counter()
        path = Path(path)
        name = name or _safe_name(path.stem)
        data = self.analyze(path)
        self._check()
        res = self.solve(data, name)
        res.seconds = time.perf_counter() - t_start
        self._report(phase="done", message=f"Listo: {res.bvh.name}")
        return res

    def analyze(self, path) -> ClipData:
        path = Path(path)
        c = self.ccfg
        cfg = self.cfg
        self._report(phase="open", done=0, total=0, message="Abriendo vídeo…")
        reader = VideoReader(path)
        try:
            if c.rotate == "auto":
                self._report(phase="orient", message="Detectando orientación…")
                extra = detect_orientation(reader.sample(10))
            else:
                extra = int(c.rotate) % 360
            log.info("Clip %s: %dx%d %.2f fps, %d frames, rotación extra %d°", path.name,
                     reader.width, reader.height, reader.fps, reader.frames, extra)
            return self._detect(reader, extra)
        finally:
            reader.close()

    def _make_models(self):
        c = self.ccfg
        names = [m for m in c.model.replace(",", "+").split("+") if m]
        ok = [m for m in names if model_path(m).exists()]
        if not ok:
            ok = ["full"]
        if ok != names:
            log.warning("Modelos no encontrados en models/: %s", ", ".join(set(names) - set(ok)))
        scfg = copy.deepcopy(self.cfg.segmentation)
        scfg.enabled = bool(c.segmentation and scfg.enabled)
        seg = Segmenter(scfg)
        engines = []
        for m in ok:
            pcfg = copy.deepcopy(self.cfg.pose)
            pcfg.model = m
            pcfg.mirror = False
            pcfg.min_detection_conf = 0.4
            pcfg.min_presence_conf = 0.4
            pcfg.min_tracking_conf = 0.4
            engines.append((PoseEngine(pcfg, self.cfg.enhancer, want_mask=seg.needs_pose_mask and not engines),
                            False))
            if c.tta_flip:
                engines.append((PoseEngine(pcfg, self.cfg.enhancer), True))
        hands = face = None
        if c.hands:
            from .hands import HandTracker
            hands = HandTracker(self.cfg.hands)
            hands.raw = True
            if not hands.start(threaded=False):
                hands = None
        if c.face:
            from .face import FaceTracker
            face = FaceTracker(self.cfg.face)
            face.raw = True
            if not face.start(threaded=False):
                face = None
        return seg, engines, hands, face

    def _detect(self, reader: VideoReader, extra_rot: int) -> ClipData:
        c = self.ccfg
        seg, engines, hands, face = self._make_models()
        live = None
        if self.on_pose is not None:
            live = Retargeter(self.cfg.retarget, c.mirror, self.cfg.hands, self.cfg.face)
            live.calibration = None
            live_enh = PoseEnhancer(self.cfg.enhancer)
        T = []
        rows = []
        total = reader.frames
        if c.end_s > 0:
            total = min(total, int((c.end_s - c.start_s) * reader.fps) + 1) if total else 0
        elif c.start_s > 0 and total:
            total = max(0, total - int(c.start_s * reader.fps))
        self._report(phase="detect", done=0, total=total, message="Analizando fotogramas…")
        prev_body = None
        pose_mask = None
        face_names: list = []
        t0 = time.perf_counter()
        last_preview = 0.0
        size = (0, 0)
        try:
            for t, full in reader:
                self._check()
                if t < c.start_s:
                    continue
                if c.end_s > 0 and t > c.end_s:
                    break
                full = rotate_image(full, extra_rot)
                h, w = full.shape[:2]
                s = c.max_input_dim / max(h, w)
                small = cv2.resize(full, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) \
                    if s < 1 else full
                sh, sw = small.shape[:2]
                size = (sw, sh)
                ts_ms = int(round(t * 1000))
                mask = seg.compute(small, ts_ms, pose_mask, prev_body)
                inp = seg.apply(small, mask)
                flipped = None
                dets = []
                for eng, is_flip in engines:
                    if is_flip:
                        if flipped is None:
                            flipped = np.ascontiguousarray(inp[:, ::-1])
                        r = eng.detect(flipped, ts_ms)
                        dets.append(unflip(r) if r is not None else None)
                    else:
                        dets.append(eng.detect(inp, ts_ms))
                det = fuse(dets)
                row = None
                hres, fres = {}, None
                if det is not None:
                    img_lm, world, vis, pmask = det
                    if pmask is not None:
                        pose_mask = pmask
                    conf = vis.copy()
                    if mask is not None and self.cfg.segmentation.validate_landmarks:
                        conf = conf * np.where(Segmenter.sample(mask, img_lm) > 0.3, 1.0, 0.5)
                    prev_body = (img_lm.copy(), vis.copy())
                    hh = np.full((2, 21, 3), np.nan)
                    if hands is not None:
                        hres = hands.process_now(full, img_lm, vis, t)
                        for k, side in enumerate(SIDES):
                            if side in hres:
                                hh[k] = hres[side].pts
                    fq = np.full(4, np.nan)
                    fb = None
                    if face is not None:
                        fres = face.process_now(full, img_lm, vis, t)
                        if fres is not None:
                            fq = np.asarray(fres.q, dtype=np.float64)
                            if fres.blend:
                                if not face_names:
                                    face_names = list(fres.blend)
                                fb = [fres.blend.get(n, np.nan) for n in face_names]
                    row = (img_lm, world, vis, conf, hh, fq, fb)
                    if live is not None:
                        we, ce = live_enh.process(world, conf, t)
                        p = PoseResult(img_lm, world, we, ce, vis, None, t)
                        fr = live.process(p, sw / sh, hres, fres)
                        self.on_pose(fr)
                else:
                    prev_body = None
                T.append(t)
                rows.append(row)
                now = time.perf_counter()
                n = len(T)
                if self.on_preview is not None and c.preview and now - last_preview > 0.1:
                    last_preview = now
                    pose_ns = None
                    if row is not None:
                        pose_ns = SimpleNamespace(image_lm=row[0], conf_raw=row[2], mask=None)
                    self.on_preview(small, mask, pose_ns, hres, fres)
                if n % 5 == 0 or n == total:
                    el = now - t0
                    rate = n / el if el > 0 else 0.0
                    eta = (total - n) / rate if rate > 0 and total else None
                    self._report(done=n, fps=round(rate, 1), eta=None if eta is None else round(eta, 1))
        finally:
            for eng, _ in engines:
                eng.close()
            seg.close()
            if hands:
                hands.stop()
            if face:
                face.stop()
        if not T:
            raise ValueError("El vídeo no tiene fotogramas en el rango elegido")
        return self._pack(T, rows, face_names, reader.fps, extra_rot, size)

    @staticmethod
    def _pack(T, rows, face_names, fps, rot, size) -> ClipData:
        n = len(T)
        valid = np.array([r is not None for r in rows])
        img = np.zeros((n, N_LM, 3))
        world = np.zeros((n, N_LM, 3))
        vis = np.zeros((n, N_LM))
        conf = np.zeros((n, N_LM))
        hands = np.full((n, 2, 21, 3), np.nan)
        fq = np.full((n, 4), np.nan)
        fb = np.full((n, len(face_names)), np.nan)
        for i, r in enumerate(rows):
            if r is None:
                continue
            img[i], world[i], vis[i], conf[i], hands[i], fq[i] = r[:6]
            if r[6] is not None and len(r[6]) == len(face_names):
                fb[i] = r[6]
        w, h = size
        return ClipData(np.array(T, dtype=np.float64), valid, img, world, vis, conf, hands, fq, fb,
                        face_names, (w / h) if h else 16 / 9, fps, rot, size)

    def refine(self, d: ClipData) -> dict:
        c = self.ccfg
        t, valid = d.t, d.valid
        thr = self.cfg.enhancer.visibility_threshold
        ok = valid[:, None] & (d.conf >= thr)
        world, filled = fill_gaps(d.world, ok, t, c.fill_gap_s)
        conf = np.where(filled, np.maximum(d.conf, thr + 0.1), d.conf)
        world = smooth_segments(world, t, valid, c.min_cutoff, c.beta)
        img_lm = smooth_segments(d.image_lm, t, valid, c.min_cutoff * 1.5, c.beta)
        hands = d.hands.copy()
        for k in range(2):
            hv = valid & ~np.isnan(hands[:, k, 0, 0])
            h, hf = fill_gaps(np.nan_to_num(hands[:, k]), hv, t, min(c.fill_gap_s, 0.3))
            hv2 = hv | hf
            h = smooth_segments(h, t, hv2, c.hand_min_cutoff, 1.0)
            hands[:, k] = np.where(hv2[:, None, None], h, np.nan)
        fv = valid & ~np.isnan(d.face_q[:, 0])
        fq = np.nan_to_num(d.face_q)
        for i in range(1, len(fq)):
            if fv[i] and np.dot(fq[i], fq[i - 1]) < 0:
                fq[i] = -fq[i]
        fq, ff = fill_gaps(fq, fv, t, min(c.fill_gap_s, 0.4))
        fv2 = fv | ff
        fq = smooth_quats(fq, t, fv2, c.face_min_cutoff, 0.8)
        fq = np.where(fv2[:, None], fq, np.nan)
        fb = d.face_blend
        if fb.shape[1]:
            bv = valid & ~np.isnan(fb[:, 0])
            fb2, bf = fill_gaps(np.nan_to_num(fb), bv, t, min(c.fill_gap_s, 0.4))
            bv2 = bv | bf
            fb2 = np.clip(smooth_segments(fb2, t, bv2, 3.0, 1.5), 0, 1)
            fb = np.where(bv2[:, None], fb2, np.nan)
        return {"world": world, "conf": conf, "image_lm": img_lm, "hands": hands, "face_q": fq,
                "face_blend": fb}

    def _calibration(self, d: ClipData, r: dict, rt: Retargeter):
        c = self.ccfg
        lengths = median_bone_lengths(r["world"], d.vis, d.valid)
        if c.calibration == "saved":
            cal = Calibration.load()
            if cal is not None:
                return cal, "guardada", cal.limb_lengths or lengths
        if c.calibration in ("auto", "tpose", "saved"):
            idx = find_tpose(r["world"], d.vis, d.valid)
            if idx is not None:
                samples = [PoseResult(r["image_lm"][i], d.world[i], r["world"][i], r["conf"][i],
                                      d.vis[i], None, float(d.t[i])) for i in idx]
                faces = [r["face_q"][i] for i in idx if not np.isnan(r["face_q"][i, 0])]
                try:
                    cal, _ = rt.calibrate(samples, d.aspect, save=False,
                                          face_samples=faces if len(faces) >= len(idx) // 3 else None)
                    merged = dict(lengths)
                    merged.update(cal.limb_lengths)
                    cal.limb_lengths = merged
                    cal.root_ref = {}
                    return cal, f"T-pose del clip ({d.t[idx[0]]:.1f}s)", merged
                except ValueError as e:
                    log.info("T-pose del clip descartada: %s", e)
        if c.calibration == "none":
            return None, "ninguna", lengths
        return estimate_calibration(r["world"], d.vis, d.valid, lengths), "estimada del clip", lengths

    def solve(self, d: ClipData, name: str) -> ClipResult:
        c = self.ccfg
        warnings = []
        n_valid = int(d.valid.sum())
        if n_valid < 2:
            raise ValueError("No se detectó a ninguna persona en el clip")
        self._report(phase="refine", message="Refinando trayectorias…", done=0, total=len(d.t))
        r = self.refine(d)
        self._check()
        rcfg = copy.deepcopy(self.cfg.retarget)
        rcfg.foot_lock = c.foot_lock
        rcfg.root_motion = c.root_motion
        rt = Retargeter(rcfg, c.mirror, self.cfg.hands, self.cfg.face)
        rt.smooth_root = False
        cal, cal_mode, lengths = self._calibration(d, r, rt)
        rt.calibration = cal
        rt.reset()
        ecfg = copy.deepcopy(self.cfg.enhancer)
        ecfg.kalman = False
        ecfg.one_euro = False
        ecfg.predict_ms = 0.0
        enh = PoseEnhancer(ecfg)
        enh.set_bone_lengths(lengths)
        rec = SessionRecorder()
        rec.start()
        names = d.face_names
        prev_t = None
        for i in range(len(d.t)):
            self._check()
            if not d.valid[i]:
                continue
            t = float(d.t[i])
            if prev_t is not None and t - prev_t > 0.5:
                enh.reset()
                rt.reset()
            prev_t = t
            we, ce = enh.process(r["world"][i], r["conf"][i], t)
            pose = PoseResult(r["image_lm"][i], d.world[i], we, ce, d.vis[i], None, t)
            hands = {s: SimpleNamespace(pts=r["hands"][i, k]) for k, s in enumerate(SIDES)
                     if not np.isnan(r["hands"][i, k, 0, 0])}
            face = None
            if not np.isnan(r["face_q"][i, 0]):
                blend = {}
                if names:
                    row = r["face_blend"][i]
                    blend = {nm: float(v) for nm, v in zip(names, row) if not np.isnan(v)}
                face = SimpleNamespace(q=r["face_q"][i], blend=blend)
            fr = rt.process(pose, d.aspect, hands, face)
            rec.add(pose, fr, hands, face)
            if i % 20 == 0:
                self._report(done=i + 1)
        fps = float(min(max(round(d.fps), 1), 120))
        self._report(phase="export", message="Exportando…")
        npz, bvh = rec.stop(name=name, fps=fps, scale=self.cfg.export.bvh_scale)
        if npz is None:
            raise ValueError("No hay suficientes fotogramas con persona para exportar")
        unity = fbx = None
        if c.export_unity:
            from .unity_export import write_unity_clip
            unity = write_unity_clip(npz, fps=fps)
        if c.export_fbx:
            from .blender import bvh_to_fbx, find_blender
            exe = find_blender(self.cfg.export.blender_path)
            if exe:
                self._report(message="Convirtiendo a FBX con Blender…")
                try:
                    fbx = bvh_to_fbx(bvh, blender=exe)
                except Exception as e:
                    warnings.append(str(e))
            else:
                warnings.append("Blender no encontrado: no se generó FBX")
        detected = n_valid / len(d.t)
        if detected < 0.6:
            warnings.append(f"Persona detectada solo en el {detected * 100:.0f}% de los fotogramas")
        return ClipResult(name, npz, bvh, unity, fbx, n_valid, detected, float(d.t[-1] - d.t[0]), fps,
                          cal_mode, d.rotation, 0.0, warnings)


def _safe_name(stem: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem).strip("_") or "clip"
    base = f"clip_{keep[:40]}"
    out = base
    k = 2
    while (RECORDINGS_DIR / f"{out}.npz").exists():
        out = f"{base}_{k}"
        k += 1
    return out
