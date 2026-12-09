from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from .bridge import Bridge
from .capture_adb import CaptureManager
from .config import Config
from .export import SessionRecorder, load_session
from .retarget import LM_ES, Retargeter, forward_kinematics, tpose_check
from .segmentation import Segmenter
from .skeleton import BONE_NAMES, BONES, DRAW_CONNECTIONS

log = logging.getLogger("pipeline")
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]


class StageTimer:
    def __init__(self):
        self.ms: dict[str, float] = {}

    def put(self, name: str, ms: float):
        prev = self.ms.get(name)
        self.ms[name] = ms if prev is None else prev * 0.9 + ms * 0.1

    def as_dict(self):
        return {k: round(v, 2) for k, v in self.ms.items()}


class MocapPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.bridge = Bridge(cfg.bridge.udp_enabled, cfg.bridge.udp_targets)
        self.retarget = Retargeter(cfg.retarget, cfg.pose.mirror, cfg.hands, cfg.face)
        self.hands = None
        self.face = None
        self.recorder = SessionRecorder()
        self.capture: CaptureManager | None = None
        self.segmenter: Segmenter | None = None
        self.engine = None
        self.timer = StageTimer()
        self.state = "idle"
        self.message = ""
        self.preview_mode = "overlay"
        self.preview_clients = 0
        self.preview_jpeg: bytes | None = None
        self.preview_version = 0
        self.fps = 0.0
        self.quality = 0.0
        self.tracking = False
        self._thread = None
        self._running = False
        self._calib = None
        self._pose_mask = None
        self._times: list[float] = []
        self._last_preview = 0.0
        self._replay_thread = None
        self._replaying = False
        self.last_files: list[str] = []
        self.missing_parts: list[str] = []
        self._orient_votes = 0
        self._orient_bin = 0
        self._orient_msg_t = 0.0
        self._prev_body = None
        self._hands_now = {}
        self._face_now = None
        self._clip_proc = None
        self._clip_thread = None
        self.clip_status: dict | None = None

    def start(self):
        self.cancel_clip()
        if self._running:
            return
        self._running = True
        self.state = "loading"
        self.message = "Cargando modelos…"
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self.capture:
            self.capture.stop()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None
        if self.recorder.active:
            self.stop_recording()
        self.state = "idle"
        self.message = "Detenido"
        self.tracking = False

    def calibrate(self, timeout: float = 20.0):
        self._calib = {"phase": "countdown", "t": time.time() + timeout, "samples": [], "stable": 0}
        self.message = "Calibración: ponte en T-pose de frente, palmas hacia abajo…"

    def start_recording(self):
        self.recorder.start()
        self.bridge.send_event("record", active=True)

    def stop_recording(self):
        npz, bvh = self.recorder.stop(fps=self.cfg.export.bvh_fps, scale=self.cfg.export.bvh_scale)
        self.bridge.send_event("record", active=False)
        if npz:
            self.last_files = [npz.name, bvh.name]
            self.message = f"Grabado: {bvh.name}"
        else:
            self.message = "Grabación vacía (no se detectó a nadie)"
        return npz, bvh

    def replay(self, path, loop: bool = False):
        self.stop_replay()
        data = load_session(path)
        self._replaying = True

        def run():
            bones = [str(b) for b in data["bones"]]
            t = data["t"] - data["t"][0]
            while self._replaying:
                t0 = time.perf_counter()
                for i in range(len(t)):
                    if not self._replaying:
                        break
                    delay = t[i] - (time.perf_counter() - t0)
                    if delay > 0:
                        time.sleep(delay)
                    rot = {b: data["rot"][i, j] for j, b in enumerate(bones)}
                    for name, parent, _ in BONES:
                        if name not in rot:
                            rot[name] = rot[parent]
                    J = forward_kinematics(rot, data["root"][i])
                    self.bridge.send_pose({
                        "t": float(t[i]), "q": float(data["quality"][i]),
                        "root": data["root"][i].round(4).tolist(),
                        "rot": {b: rot[b].round(5).tolist() for b in BONE_NAMES},
                        "joints": {k: v.round(4).tolist() for k, v in J.items()},
                        "replay": True})
                if not loop:
                    break
            self._replaying = False
            self.bridge.send_event("replay", active=False)

        self._replay_thread = threading.Thread(target=run, daemon=True)
        self._replay_thread.start()
        self.bridge.send_event("replay", active=True)

    def stop_replay(self):
        self._replaying = False
        if self._replay_thread:
            self._replay_thread.join(timeout=2)
        self._replay_thread = None

    @property
    def clip_running(self) -> bool:
        return self._clip_thread is not None and self._clip_thread.is_alive()

    def process_clip(self, path, options: dict | None = None):
        from .clip import Cancelled, ClipProcessor
        if self.clip_running:
            raise RuntimeError("Ya se está procesando un clip")
        self.stop()
        self.stop_replay()
        if options:
            self.cfg.update({"clip": options})
        proc = ClipProcessor(self.cfg, on_progress=self._clip_progress, on_preview=self._clip_preview,
                             on_pose=self._clip_pose)
        self._clip_proc = proc
        self.clip_status = {"file": path.name, "phase": "open", "done": 0, "total": 0, "fps": 0.0,
                            "eta": None, "message": "", "result": None, "error": None}

        def run():
            self.state, self.message = "clip", f"Procesando {path.name}…"
            try:
                res = proc.run(path)
                info = res.to_dict()
                self.clip_status.update(phase="done", result=info)
                self.last_files = [f for f in (info["bvh"], info["fbx"], info["unity"], info["npz"]) if f]
                warn = f" · {'; '.join(res.warnings)}" if res.warnings else ""
                self.message = (f"Clip listo: {info['frames']} fotogramas en {info['seconds']:.0f} s, "
                                f"calibración {info['calibration']}{warn}")
                self.state = "idle"
                self.replay(res.npz, loop=True)
            except Cancelled:
                self.clip_status.update(phase="cancelled")
                self.state, self.message = "idle", "Procesado del clip cancelado"
            except Exception as e:
                log.exception("Fallo procesando el clip")
                self.clip_status.update(phase="error", error=str(e))
                self.state, self.message = "error", f"Clip: {e}"
            finally:
                self.fps = 0.0
                self.tracking = False

        self._clip_thread = threading.Thread(target=run, name="clip", daemon=True)
        self._clip_thread.start()

    def cancel_clip(self):
        if self._clip_proc is not None and self.clip_running:
            self._clip_proc.cancel()
            self._clip_thread.join(timeout=10)

    def _clip_progress(self, p: dict):
        if self.clip_status is not None:
            self.clip_status.update(p)
        self.fps = float(p.get("fps") or 0.0)
        if p.get("message"):
            self.message = p["message"]

    def _clip_preview(self, img, mask, pose, hands, face):
        self.tracking = pose is not None
        self._hands_now = hands or {}
        self._face_now = face
        if self.preview_clients > 0:
            self._render_preview(img, mask, pose)

    def _clip_pose(self, frame):
        self.quality = frame.quality
        self.bridge.send_pose(frame.to_message(include_joints=True))

    def status(self) -> dict:
        cap = self.capture.status if self.capture else {}
        cal = self.retarget.calibration
        return {
            "state": self.state, "message": self.message, "fps": round(self.fps, 1),
            "quality": round(self.quality, 1), "tracking": self.tracking,
            "stages_ms": self.timer.as_dict(), "capture": cap,
            "calibrated": cal is not None,
            "calibration": ({"height": round(cal.height_est, 2), "leg": round(cal.leg_len_user, 2)}
                            if cal else None),
            "calibrating": self._calib["phase"] if self._calib else None,
            "recording": self.recorder.active, "rec_frames": self.recorder.n,
            "replaying": self._replaying, "last_files": self.last_files,
            "ws_clients": self.bridge.ws.count, "preview_mode": self.preview_mode,
            "missing_parts": self.missing_parts if self.tracking else [],
            "rotate": int(self.cfg.capture.rotate),
            "clip": self.clip_status,
            "head_debug": {k: (None if v is None else [round(float(x), 4) for x in v])
                           for k, v in getattr(self.retarget, "head_debug", {}).items()},
        }

    def _init_models(self):
        from .pose_engine import PoseEngine
        self.segmenter = Segmenter(self.cfg.segmentation)
        self.engine = PoseEngine(self.cfg.pose, self.cfg.enhancer,
                                 want_mask=self.segmenter.needs_pose_mask)
        cal = self.retarget.calibration
        if cal:
            self.engine.enhancer.set_bone_lengths(cal.limb_lengths)
        from .hands import HandTracker
        self.hands = HandTracker(self.cfg.hands)
        if not self.hands.start():
            self.hands = None
        from .face import FaceTracker
        self.face = FaceTracker(self.cfg.face)
        if not self.face.start():
            self.face = None

    def _run(self):
        try:
            self._init_models()
        except Exception as e:
            log.exception("Error cargando modelos")
            self.state, self.message = "error", str(e)
            self._running = False
            return
        self.capture = CaptureManager(self.cfg.capture)
        self.capture.start()
        self.state = "running"
        self.message = "Esperando vídeo…"
        last_pose_t = 0.0
        try:
            while self._running:
                fr = self.capture.get_frame(timeout=0.5)
                if fr is None:
                    self.fps = 0.0
                    continue
                self._process(fr)
                if self.tracking:
                    last_pose_t = time.time()
                elif time.time() - last_pose_t > 1.0:
                    self.quality = 0.0
        except Exception as e:
            log.exception("Fallo en el pipeline")
            self.state, self.message = "error", str(e)
        finally:
            self.capture.stop()
            if self.engine:
                self.engine.close()
            if self.segmenter:
                self.segmenter.close()
            if self.hands:
                self.hands.stop()
                self.hands = None
            if self.face:
                self.face.stop()
                self.face = None

    def _process(self, fr):
        cfg = self.cfg
        t0 = time.perf_counter()
        img = fr.image
        h, w = img.shape[:2]
        s = cfg.pose.max_input_dim / max(h, w)
        if s < 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        aspect = w / h
        ts_ms = int(fr.t_capture * 1000)

        body = self._prev_body if self._prev_body and fr.t_capture - self._prev_body[2] < 0.5 else None
        mask = self.segmenter.compute(img, ts_ms, self._pose_mask, body[:2] if body else None)
        inp = self.segmenter.apply(img, mask)
        t1 = time.perf_counter()

        sampler = None
        if mask is not None and cfg.segmentation.validate_landmarks:
            sampler = lambda lm: Segmenter.sample(mask, lm)
        pose = self.engine.process(inp, ts_ms, fr.t_capture, sampler)
        t2 = time.perf_counter()
        self.tracking = pose is not None

        frame = None
        if pose is not None:
            if self.segmenter.needs_pose_mask and pose.mask is not None:
                self._pose_mask = pose.mask
            self._prev_body = (pose.image_lm.copy(), pose.conf_raw.copy(), fr.t_capture)
            self.retarget.mirror = cfg.pose.mirror
            hands = None
            if self.hands is not None and cfg.hands.enabled:
                self.hands.submit(fr.image, pose.image_lm, pose.conf_raw, fr.t_capture)
                hands = self.hands.latest(fr.t_capture)
                self.timer.put("hands", self.hands.ms)
            self._hands_now = hands or {}
            face = None
            if self.face is not None and cfg.face.enabled:
                self.face.submit(fr.image, pose.image_lm, pose.conf_raw, fr.t_capture)
                face = self.face.latest(fr.t_capture)
                self.timer.put("face", self.face.ms)
            self._face_now = face
            frame = self.retarget.process(pose, aspect, hands, face)
            self.quality = frame.quality
            self.missing_parts = [LM_ES[i] for i in LM_ES if pose.conf_raw[i] < 0.4]
            self._auto_orient(pose, w, h)
            self._handle_calibration(pose, aspect, face)
            if not self._replaying:
                self.bridge.send_pose(frame.to_message(include_joints=True))
            self.recorder.add(pose, frame, hands, face)
            if self.message.startswith("Esperando") or (
                    self.message.startswith("Imagen girada") and time.time() - self._orient_msg_t > 5):
                self.message = "Tracking activo"
        t3 = time.perf_counter()

        self.timer.put("segmentation", (t1 - t0) * 1000)
        self.timer.put("pose_enhancer", (t2 - t1) * 1000)
        self.timer.put("retarget_send", (t3 - t2) * 1000)
        self.timer.put("frame_to_send", (t3 - fr.t_capture) * 1000)
        now = time.perf_counter()
        self._times.append(now)
        self._times = [x for x in self._times if now - x < 1.0]
        self.fps = float(len(self._times))

        if self.preview_clients > 0 and now - self._last_preview >= 1.0 / max(1, cfg.ui.preview_fps):
            self._last_preview = now
            t4 = time.perf_counter()
            self._render_preview(img, mask if mask is not None else (pose.mask if pose else None), pose)
            self.timer.put("preview", (time.perf_counter() - t4) * 1000)

    def _auto_orient(self, pose, w, h):
        cap = self.cfg.capture
        if not cap.auto_rotate or self._calib or self.recorder.active:
            return
        c = pose.conf_raw
        if min(c[11], c[12], c[23], c[24]) < 0.6:
            self._orient_votes = 0
            return
        lm = pose.image_lm[:, :2] * [w, h]
        v = (lm[11] + lm[12]) / 2 - (lm[23] + lm[24]) / 2
        ang = float(np.degrees(np.arctan2(v[0], -v[1]))) % 360
        b = int(round(ang / 90.0)) % 4 * 90
        if b == 0 or abs((ang - b + 180) % 360 - 180) > 30:
            self._orient_votes = 0
            return
        self._orient_votes = self._orient_votes + 1 if b == self._orient_bin else 1
        self._orient_bin = b
        if self._orient_votes >= 15:
            cap.rotate = (int(cap.rotate) + 360 - b) % 360
            self._orient_votes = 0
            self.engine.enhancer.reset()
            self._prev_body = None
            self.message = f"Imagen girada automáticamente (rotación {cap.rotate}°)"
            self._orient_msg_t = time.time()
            log.info("Auto-orientación: rotate=%d", cap.rotate)

    def _handle_calibration(self, pose, aspect, face=None):
        c = self._calib
        if not c:
            return
        now = time.time()
        reason = tpose_check(pose.world, pose.conf_raw)
        if c["phase"] == "countdown":
            left = c["t"] - now
            c["stable"] = c["stable"] + 1 if reason is None else 0
            c["reason"] = reason
            self.bridge.send_event("calib", phase="countdown", left=round(max(left, 0), 1),
                                   waiting=reason or "¡Bien! Mantén la pose…")
            if reason:
                self.message = f"Calibración: {reason}"
            if c["stable"] >= 8:
                c["phase"], c["t"] = "collect", now + 1.5
                self.message = "Midiendo… no te muevas"
                self.bridge.send_event("calib", phase="collect")
            elif left <= 0:
                self._calib = None
                msg = f"Calibración fallida: {reason or 'no se detectó una T-pose estable'}"
                self.message = msg
                self.bridge.send_event("calib", phase="done", ok=False, message=msg)
            return
        if c["phase"] == "collect":
            if reason is None:
                c["samples"].append(pose)
                if face is not None:
                    c.setdefault("face", []).append(face.q)
            if now >= c["t"]:
                self._calib = None
                try:
                    faces = c.get("face", [])
                    cal, msg = self.retarget.calibrate(
                        c["samples"], aspect,
                        face_samples=faces if len(faces) >= max(3, len(c["samples"]) // 3) else None)
                    if cal.face_rest is not None:
                        msg += " · cara neutra calibrada"
                    self.engine.enhancer.set_bone_lengths(cal.limb_lengths)
                    self.engine.enhancer.reset()
                    ok = True
                except ValueError as e:
                    msg, ok = f"Calibración fallida: {e}", False
                self.message = msg
                self.bridge.send_event("calib", phase="done", ok=ok, message=msg)

    def _render_preview(self, img, mask, pose):
        cfg = self.cfg
        mode = self.preview_mode
        h, w = img.shape[:2]
        if mask is not None and mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h))
        if mode == "mask" and mask is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            m = mask[..., None]
            tint = np.array([255, 210, 40], np.float32)
            out = (m * (0.35 + 0.65 * gray[..., None]) * tint).astype(np.uint8)
        elif mode == "overlay" and mask is not None:
            out = (img.astype(np.float32) * (0.3 + 0.7 * mask[..., None])).astype(np.uint8)
        else:
            out = img.copy()
        if pose is not None:
            pts = (pose.image_lm[:, :2] * [w, h]).astype(int)
            conf = pose.conf_raw
            for a, b in DRAW_CONNECTIONS:
                c = min(conf[a], conf[b])
                col = (80, 255, 80) if c > 0.6 else (0, 200, 255) if c > 0.3 else (60, 60, 255)
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
            for i, p in enumerate(pts):
                if i > 10 or i == 0:
                    cv2.circle(out, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if self._face_now is not None:
            for p in (self._face_now.img * [w, h]).astype(int):
                cv2.circle(out, tuple(p), 1, (60, 230, 255), -1)
        for r in self._hands_now.values():
            hp = (r.img * [w, h]).astype(int)
            for a, b in HAND_LINKS:
                cv2.line(out, tuple(hp[a]), tuple(hp[b]), (255, 80, 255), 1, cv2.LINE_AA)
        if cfg.pose.mirror:
            out = cv2.flip(out, 1)
        if self._calib:
            label = "T-POSE" if self._calib["phase"] == "countdown" else "QUIETO"
            col = (0, 255, 255) if self._calib.get("stable", 0) == 0 else (80, 255, 80)
            cv2.putText(out, label, (w // 2 - 80, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(out, label, (w // 2 - 80, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3, cv2.LINE_AA)
        txt = f"{self.fps:.0f} FPS  Q {self.quality:.0f}%"
        cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        pw = cfg.ui.preview_width
        if w > pw:
            out = cv2.resize(out, (pw, int(h * pw / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, cfg.ui.jpeg_quality])
        if ok:
            self.preview_jpeg = buf.tobytes()
            self.preview_version += 1


assert "Hips" in BONE_NAMES
