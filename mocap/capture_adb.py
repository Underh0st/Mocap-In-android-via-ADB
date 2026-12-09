from __future__ import annotations

import glob
import logging
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import THIRD_PARTY_DIR, CaptureCfg

log = logging.getLogger("capture")

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class DeviceWaiting(Exception):
    pass


@dataclass
class Frame:
    image: np.ndarray
    t_capture: float
    index: int


_ADB_CACHE: dict = {}


def _adb_version(path: str) -> tuple:
    try:
        out = subprocess.run([path, "version"], capture_output=True, text=True, timeout=5,
                             creationflags=_NO_WINDOW).stdout
        m = re.search(r"version (\d+)\.(\d+)\.(\d+)", out)
        return tuple(int(x) for x in m.groups()) if m else (0,)
    except Exception:
        return (0,)


def find_adb(configured: str = "") -> str | None:
    if configured and os.path.isfile(configured):
        return configured
    if os.environ.get("ADB") and os.path.isfile(os.environ["ADB"]):
        return os.environ["ADB"]
    if "best" in _ADB_CACHE:
        return _ADB_CACHE["best"]
    exe = "adb.exe" if sys.platform == "win32" else "adb"
    home = Path.home()
    cands = [os.path.join(d, exe) for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    scrcpy = shutil.which("scrcpy")
    if scrcpy:
        cands.append(str(Path(scrcpy).parent / exe))
    cands += [
        str(THIRD_PARTY_DIR / "scrcpy" / exe),
        os.path.join(os.environ.get("ANDROID_HOME", ""), "platform-tools", exe),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", exe),
        str(home / "Library/Android/sdk/platform-tools/adb"),
        str(home / "Android/Sdk/platform-tools/adb"),
        "C:\\adb\\adb.exe", "C:\\platform-tools\\adb.exe",
    ]
    seen, found = set(), []
    for c in cands:
        if c and os.path.isfile(c):
            key = os.path.normcase(os.path.realpath(c))
            if key not in seen:
                seen.add(key)
                found.append((_adb_version(c), c))
    if not found:
        return None
    best = max(found, key=lambda x: x[0])[1]
    _ADB_CACHE["best"] = best
    if len({v for v, _ in found}) > 1:
        log.info("Varios adb encontrados; se usa el más nuevo: %s", best)
    return best


def run_adb(adb: str, args: list[str], serial: str = "", timeout: float = 10.0) -> str:
    cmd = [adb] + (["-s", serial] if serial else []) + args
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                         creationflags=_NO_WINDOW)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}: {out.stderr.strip() or out.stdout.strip()}")
    return out.stdout


def list_devices(adb: str | None = None) -> list[dict]:
    adb = adb or find_adb()
    if not adb:
        return []
    try:
        txt = run_adb(adb, ["devices", "-l"], timeout=8)
    except Exception as e:
        log.warning("adb devices falló: %s", e)
        return []
    devs = []
    for line in txt.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        model = next((p.split(":", 1)[1] for p in parts if p.startswith("model:")), "")
        devs.append({"serial": parts[0], "state": parts[1], "model": model})
    return devs


def find_scrcpy_server(configured: str = "", version: str = "") -> tuple[str | None, str | None]:
    cands = [configured, os.environ.get("SCRCPY_SERVER_PATH", ""),
             str(THIRD_PARTY_DIR / "scrcpy" / "scrcpy-server")]
    scrcpy = shutil.which("scrcpy")
    if scrcpy:
        cands.append(str(Path(scrcpy).resolve().parent / "scrcpy-server"))
    cands += ["/usr/local/share/scrcpy/scrcpy-server", "/usr/share/scrcpy/scrcpy-server",
              "/opt/homebrew/share/scrcpy/scrcpy-server"]
    cands += sorted(glob.glob("/opt/homebrew/Cellar/scrcpy/*/share/scrcpy/scrcpy-server"))
    cands += sorted(glob.glob("/usr/local/Cellar/scrcpy/*/share/scrcpy/scrcpy-server"))
    path = next((c for c in cands if c and os.path.isfile(c)), None)
    if not path:
        return None, None
    if not version:
        side = Path(path + ".version")
        if side.exists():
            version = side.read_text().strip()
    if not version:
        exe = Path(path).parent / ("scrcpy.exe" if sys.platform == "win32" else "scrcpy")
        for e in [str(exe), scrcpy]:
            if e and os.path.isfile(e):
                try:
                    out = subprocess.run([e, "--version"], capture_output=True, text=True,
                                         timeout=10, creationflags=_NO_WINDOW).stdout
                    m = re.search(r"scrcpy\s+v?(\d+\.\d+(?:\.\d+)?)", out)
                    if m:
                        version = m.group(1)
                        break
                except Exception:
                    pass
    return path, version or None


class H264Decoder:
    def __init__(self):
        import av
        self._av = av
        self.ctx = av.CodecContext.create("h264", "r")
        try:
            self.ctx.thread_type = "SLICE"
        except Exception:
            pass
        try:
            self.ctx.options = {"flags": "low_delay"}
        except Exception:
            pass

    def decode_packet(self, data: bytes) -> list[np.ndarray]:
        frames = self.ctx.decode(self._av.Packet(data))
        return [f.to_ndarray(format="bgr24") for f in frames]

    def decode_stream(self, chunk: bytes) -> list[np.ndarray]:
        out = []
        for pkt in self.ctx.parse(chunk):
            for f in self.ctx.decode(pkt):
                out.append(f.to_ndarray(format="bgr24"))
        return out


class Source:
    name = "source"

    def open(self):
        raise NotImplementedError

    def read(self) -> np.ndarray:
        raise NotImplementedError

    def close(self):
        pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("stream cerrado por el dispositivo")
        buf += chunk
    return bytes(buf)


class ScrcpyCameraSource(Source):
    name = "scrcpy"
    REMOTE_PATH = "/data/local/tmp/scrcpy-server-mocap.jar"

    def __init__(self, cfg: CaptureCfg, adb: str, serial: str):
        self.cfg, self.adb, self.serial = cfg, adb, serial
        self.proc: subprocess.Popen | None = None
        self.sock: socket.socket | None = None
        self.port: int | None = None
        self.decoder: H264Decoder | None = None
        self.server_log: deque[str] = deque(maxlen=30)
        self._pending: deque[np.ndarray] = deque()
        self._config_packet = b""
        self.size = (0, 0)

    def open(self):
        path, version = find_scrcpy_server(self.cfg.scrcpy_server, self.cfg.scrcpy_version)
        if not path:
            raise RuntimeError("No se encontró scrcpy-server. Ejecuta: python tools/download_assets.py")
        if not version:
            raise RuntimeError("No se pudo determinar la versión de scrcpy-server "
                               "(pon capture.scrcpy_version en config.json)")
        run_adb(self.adb, ["push", path, self.REMOTE_PATH], self.serial, timeout=30)
        scid = f"{secrets.randbits(31):08x}"
        out = run_adb(self.adb, ["forward", "tcp:0", f"localabstract:scrcpy_{scid}"], self.serial)
        self.port = int(out.strip().splitlines()[-1]) if out.strip() else None
        if not self.port:
            raise RuntimeError("adb forward no devolvió puerto")
        cam = (f"camera_id={self.cfg.camera_id}" if self.cfg.camera_id
               else f"camera_facing={self.cfg.camera_facing}")
        args = [
            f"CLASSPATH={self.REMOTE_PATH}", "app_process", "/", "com.genymobile.scrcpy.Server",
            version, f"scid={scid}", "log_level=info", "tunnel_forward=true",
            "audio=false", "control=false", "cleanup=true", "video_source=camera", cam,
            f"max_size={self.cfg.max_size}", f"camera_fps={self.cfg.max_fps}",
            f"video_bit_rate={self.cfg.bit_rate}", "video_codec=h264",
            "send_device_meta=false", "send_codec_meta=true", "send_frame_meta=true",
            "send_dummy_byte=true",
        ]
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + ["shell"] + args
        log.info("Iniciando scrcpy-server %s (%s)", version, cam)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     creationflags=_NO_WINDOW)
        threading.Thread(target=self._pump_log, daemon=True).start()

        deadline = time.time() + 8.0
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("scrcpy-server terminó: " + self._last_log())
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=2.0)
                s.settimeout(3.0)
                if s.recv(1):
                    self.sock = s
                    break
                s.close()
            except OSError:
                pass
            if time.time() > deadline:
                raise RuntimeError("Timeout conectando con scrcpy-server: " + self._last_log())
            time.sleep(0.15)

        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(5.0)
        codec, w, h = struct.unpack(">III", _recv_exact(self.sock, 12))
        if codec in (0, 1):
            raise RuntimeError("El teléfono no pudo abrir la cámara: " + self._last_log())
        self.size = (w, h)
        self.decoder = H264Decoder()
        log.info("Stream de cámara %dx%d", w, h)

    def _pump_log(self):
        proc = self.proc
        if not proc or not proc.stdout:
            return
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.server_log.append(line)
                log.debug("[server] %s", line)

    def _last_log(self) -> str:
        time.sleep(0.2)
        errs = [l for l in self.server_log if "ERROR" in l or "Exception" in l]
        return (errs[-1] if errs else (self.server_log[-1] if self.server_log else "sin detalles"))

    def read(self) -> np.ndarray:
        while not self._pending:
            header = _recv_exact(self.sock, 12)
            pts_flags, size = struct.unpack(">QI", header)
            data = _recv_exact(self.sock, size)
            if pts_flags & (1 << 63):
                self._config_packet = data
                continue
            if self._config_packet:
                data = self._config_packet + data
                self._config_packet = b""
            self._pending.extend(self.decoder.decode_packet(data))
        img = self._pending.pop()
        self._pending.clear()
        return img

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self.port:
            try:
                run_adb(self.adb, ["forward", "--remove", f"tcp:{self.port}"], self.serial, timeout=3)
            except Exception:
                pass
            self.port = None


class ScreenrecordSource(Source):
    name = "screenrecord"

    def __init__(self, cfg: CaptureCfg, adb: str, serial: str):
        self.cfg, self.adb, self.serial = cfg, adb, serial
        self.proc = None
        self.decoder = None
        self._pending: deque[np.ndarray] = deque()

    def open(self):
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + [
            "exec-out", "screenrecord", "--output-format=h264",
            f"--bit-rate={self.cfg.bit_rate}", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=0, creationflags=_NO_WINDOW)
        self.decoder = H264Decoder()

    def read(self) -> np.ndarray:
        while not self._pending:
            chunk = self.proc.stdout.read(65536)
            if not chunk:
                raise EOFError("screenrecord terminó (límite de 3 min o desconexión)")
            self._pending.extend(self.decoder.decode_stream(chunk))
        img = self._pending.pop()
        self._pending.clear()
        return img

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        self.proc = None


class WebcamSource(Source):
    name = "webcam"

    def __init__(self, cfg: CaptureCfg):
        self.cfg = cfg
        self.cap = None

    def open(self):
        api = {"win32": cv2.CAP_DSHOW, "linux": cv2.CAP_V4L2}.get(sys.platform, cv2.CAP_ANY)
        self.cap = cv2.VideoCapture(self.cfg.webcam_index, api)
        if not self.cap.isOpened() and api != cv2.CAP_ANY:
            self.cap = cv2.VideoCapture(self.cfg.webcam_index, cv2.CAP_ANY)
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {self.cfg.webcam_index}")
        self.cap.set(cv2.CAP_PROP_FPS, self.cfg.max_fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self) -> np.ndarray:
        ok, img = self.cap.read()
        if not ok:
            raise EOFError("webcam sin frames")
        return img

    def close(self):
        if self.cap:
            self.cap.release()
        self.cap = None


class FileSource(Source):
    name = "file"

    def __init__(self, cfg: CaptureCfg):
        self.cfg = cfg
        self.cap = None
        self.period = 1 / 30
        self.next_t = 0.0

    def open(self):
        if not os.path.isfile(self.cfg.file_path):
            raise RuntimeError(f"No existe el archivo: {self.cfg.file_path}")
        self.cap = cv2.VideoCapture(self.cfg.file_path)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.period = 1.0 / max(1.0, min(fps, 120.0))
        self.next_t = time.perf_counter()

    def read(self) -> np.ndarray:
        ok, img = self.cap.read()
        if not ok:
            if not self.cfg.loop_file:
                raise EOFError("fin del archivo")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
            if not ok:
                raise EOFError("archivo ilegible")
        self.next_t += self.period
        delay = self.next_t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_t = time.perf_counter()
        return img

    def close(self):
        if self.cap:
            self.cap.release()
        self.cap = None


_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class CaptureManager:
    def __init__(self, cfg: CaptureCfg):
        self.cfg = cfg
        self._thread: threading.Thread | None = None
        self._running = False
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._last_returned = -1
        self._source: Source | None = None
        self._index = 0
        self._times: deque[float] = deque(maxlen=60)
        self.status = {"state": "idle", "message": "", "fps": 0.0, "width": 0, "height": 0,
                       "source": cfg.source, "serial": cfg.serial}

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        src = self._source
        if src:
            src.close()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None
        self._set("idle", "")

    def get_frame(self, timeout: float = 0.5) -> Frame | None:
        with self._cond:
            end = time.time() + timeout
            while self._running and (self._frame is None or self._frame.index == self._last_returned):
                rem = end - time.time()
                if rem <= 0:
                    return None
                self._cond.wait(rem)
            if self._frame is None or self._frame.index == self._last_returned:
                return None
            self._last_returned = self._frame.index
            return self._frame

    def _set(self, state: str, msg: str):
        self.status["state"] = state
        self.status["message"] = msg

    def _make_source(self) -> Source:
        src = self.cfg.source
        if src == "webcam":
            return WebcamSource(self.cfg)
        if src == "file":
            return FileSource(self.cfg)
        adb = find_adb(self.cfg.adb_path)
        if not adb:
            raise RuntimeError("No se encontró adb. Instala platform-tools o scrcpy (ver README).")
        devices = [d for d in list_devices(adb) if d["state"] == "device"]
        serial = self.cfg.serial
        if serial and not any(d["serial"] == serial for d in devices):
            raise DeviceWaiting(f"Esperando al dispositivo {serial}…")
        if not devices:
            others = list_devices(adb)
            if any(d["state"] == "unauthorized" for d in others):
                raise DeviceWaiting("Dispositivo NO autorizado: acepta el diálogo de depuración USB en el teléfono")
            raise DeviceWaiting("Esperando dispositivo ADB (conecta el USB y activa la depuración)…")
        serial = serial or devices[0]["serial"]
        self.status["serial"] = serial
        if src == "screenrecord":
            return ScreenrecordSource(self.cfg, adb, serial)
        return ScrcpyCameraSource(self.cfg, adb, serial)

    def _run(self):
        while self._running:
            src = None
            try:
                self._set("connecting", "Conectando…")
                src = self._make_source()
                self._source = src
                src.open()
                self._set("streaming", f"Transmitiendo ({src.name})")
                log.info("Captura activa: %s", src.name)
                while self._running:
                    img = src.read()
                    rot = _ROTATIONS.get(int(self.cfg.rotate) % 360)
                    if rot is not None:
                        img = cv2.rotate(img, rot)
                    now = time.perf_counter()
                    self._times.append(now)
                    with self._cond:
                        self._index += 1
                        self._frame = Frame(img, now, self._index)
                        self._cond.notify_all()
                    h, w = img.shape[:2]
                    self.status.update(width=w, height=h)
                    if len(self._times) > 1:
                        span = self._times[-1] - self._times[0]
                        self.status["fps"] = round((len(self._times) - 1) / span, 1) if span > 0 else 0
            except DeviceWaiting as e:
                self._set("waiting", str(e))
            except Exception as e:
                if self._running:
                    log.warning("Captura interrumpida: %s", e)
                    self._set("reconnecting", f"{type(e).__name__}: {e}")
            finally:
                if src:
                    src.close()
                self._source = None
                self.status["fps"] = 0.0
            t_end = time.time() + self.cfg.reconnect_delay_s
            while self._running and time.time() < t_end:
                time.sleep(0.05)
