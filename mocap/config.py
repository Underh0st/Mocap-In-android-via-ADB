from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RECORDINGS_DIR = ROOT / "recordings"
THIRD_PARTY_DIR = ROOT / "third_party"
WEB_DIR = ROOT / "web"
CHARACTERS_DIR = ROOT / "characters"
CALIBRATION_FILE = ROOT / "calibration.json"
CONFIG_FILE = ROOT / "config.json"
CLIPS_DIR = ROOT / "clips"


@dataclass
class CaptureCfg:
    source: str = "scrcpy"
    serial: str = ""
    adb_path: str = ""
    scrcpy_server: str = ""
    scrcpy_version: str = ""
    camera_facing: str = "back"
    camera_id: str = ""
    max_size: int = 960
    max_fps: int = 30
    bit_rate: int = 6_000_000
    rotate: int = 0
    auto_rotate: bool = True
    webcam_index: int = 0
    file_path: str = ""
    loop_file: bool = True
    reconnect_delay_s: float = 1.5


@dataclass
class SegmentationCfg:
    enabled: bool = True
    model: str = "selfie"
    apply_to_input: bool = True
    bg_suppression: float = 0.75
    threshold: float = 0.5
    dilate_frac: float = 0.03
    min_area: float = 0.01
    validate_landmarks: bool = True
    protect_body: bool = True
    body_radius: float = 0.22


@dataclass
class PoseCfg:
    model: str = "full"
    max_input_dim: int = 640
    min_detection_conf: float = 0.5
    min_presence_conf: float = 0.5
    min_tracking_conf: float = 0.5
    mirror: bool = False


@dataclass
class HandsCfg:
    enabled: bool = True
    min_cutoff: float = 1.5
    beta: float = 1.0
    wrist_weight: float = 0.8
    twist_split: float = 0.5
    debug: bool = False


@dataclass
class FaceCfg:
    enabled: bool = True
    head_weight: float = 0.9
    neck_share: float = 0.35
    min_cutoff: float = 1.0
    beta: float = 0.8
    camera_hfov_deg: float = 65.0
    blendshapes: bool = True


@dataclass
class ClipCfg:
    model: str = "full+heavy"
    max_input_dim: int = 640
    tta_flip: bool = True
    rotate: str = "auto"
    mirror: bool = False
    calibration: str = "auto"
    hands: bool = True
    face: bool = True
    segmentation: bool = True
    min_cutoff: float = 1.6
    beta: float = 0.7
    hand_min_cutoff: float = 2.5
    face_min_cutoff: float = 2.0
    fill_gap_s: float = 0.5
    foot_lock: bool = True
    root_motion: str = "xy"
    start_s: float = 0.0
    end_s: float = 0.0
    export_unity: bool = True
    export_fbx: bool = True
    preview: bool = True


@dataclass
class EnhancerCfg:
    kalman: bool = True
    kalman_q: float = 30.0
    kalman_r: float = 0.0004
    one_euro: bool = True
    min_cutoff: float = 1.2
    beta: float = 0.6
    d_cutoff: float = 1.0
    visibility_threshold: float = 0.5
    occlusion_hold_s: float = 0.4
    occlusion_relax_s: float = 1.0
    depth_stabilize: bool = True
    depth_lock: float = 0.6
    depth_hysteresis: float = 0.25
    predict_ms: float = 0.0
    mlp: bool = True


@dataclass
class RetargetCfg:
    root_motion: str = "xy"
    floor_lock: bool = True
    allow_jump: bool = True
    foot_lock: bool = False
    user_height_m: float = 1.70
    camera_hfov_deg: float = 65.0


@dataclass
class BridgeCfg:
    udp_enabled: bool = True
    udp_targets: list = field(default_factory=lambda: ["127.0.0.1:39540"])


@dataclass
class UiCfg:
    host: str = "127.0.0.1"
    port: int = 8080
    open_browser: bool = True
    preview_fps: int = 20
    preview_width: int = 480
    jpeg_quality: int = 70


@dataclass
class ExportCfg:
    bvh_scale: float = 100.0
    bvh_fps: float = 30.0
    blender_path: str = ""


@dataclass
class Config:
    capture: CaptureCfg = field(default_factory=CaptureCfg)
    segmentation: SegmentationCfg = field(default_factory=SegmentationCfg)
    pose: PoseCfg = field(default_factory=PoseCfg)
    hands: HandsCfg = field(default_factory=HandsCfg)
    face: FaceCfg = field(default_factory=FaceCfg)
    enhancer: EnhancerCfg = field(default_factory=EnhancerCfg)
    retarget: RetargetCfg = field(default_factory=RetargetCfg)
    bridge: BridgeCfg = field(default_factory=BridgeCfg)
    ui: UiCfg = field(default_factory=UiCfg)
    export: ExportCfg = field(default_factory=ExportCfg)
    clip: ClipCfg = field(default_factory=ClipCfg)

    def to_dict(self) -> dict:
        return asdict(self)

    def update(self, data: dict) -> None:
        _merge(self, data)

    def save(self, path: Path = CONFIG_FILE) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _merge(obj, data: dict) -> None:
    names = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            continue
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, int) and not isinstance(value, bool):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            setattr(obj, key, value)


def load_config(path: Path | None = None) -> Config:
    cfg = Config()
    path = Path(path) if path else CONFIG_FILE
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    for d in (MODELS_DIR, RECORDINGS_DIR, CLIPS_DIR):
        os.makedirs(d, exist_ok=True)
    return cfg
