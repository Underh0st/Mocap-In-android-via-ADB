from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
VENDOR = ROOT / "web" / "vendor"
SCRCPY = ROOT / "third_party" / "scrcpy"

SCRCPY_VERSION = "3.1"
THREE_VERSION = "0.160.0"
MP = "https://storage.googleapis.com/mediapipe-models"
POSE = {n: f"{MP}/pose_landmarker/pose_landmarker_{n}/float16/latest/pose_landmarker_{n}.task"
        for n in ("lite", "full", "heavy")}
SELFIE = f"{MP}/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
HANDS = f"{MP}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
FACE = f"{MP}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
CDN = f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}"
THREE_FILES = {
    "three.module.js": f"{CDN}/build/three.module.js",
    "addons/controls/OrbitControls.js": f"{CDN}/examples/jsm/controls/OrbitControls.js",
    "addons/loaders/GLTFLoader.js": f"{CDN}/examples/jsm/loaders/GLTFLoader.js",
    "addons/utils/BufferGeometryUtils.js": f"{CDN}/examples/jsm/utils/BufferGeometryUtils.js",
    "addons/loaders/FBXLoader.js": f"{CDN}/examples/jsm/loaders/FBXLoader.js",
    "addons/libs/fflate.module.js": f"{CDN}/examples/jsm/libs/fflate.module.js",
    "addons/curves/NURBSCurve.js": f"{CDN}/examples/jsm/curves/NURBSCurve.js",
    "addons/curves/NURBSUtils.js": f"{CDN}/examples/jsm/curves/NURBSUtils.js",
}


def fetch(url: str, dest: Path, force: bool):
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [ok] {dest.relative_to(ROOT)} (ya existe)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [descarga] {dest.relative_to(ROOT)}  <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "mocap-adb-setup"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"    {len(data) / 1024:.0f} KB")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    print("Modelos MediaPipe:")
    for n in ("full", "lite", "heavy"):
        fetch(POSE[n], MODELS / f"pose_landmarker_{n}.task", a.force)
    fetch(SELFIE, MODELS / "selfie_segmenter.tflite", a.force)
    fetch(HANDS, MODELS / "hand_landmarker.task", a.force)
    fetch(FACE, MODELS / "face_landmarker.task", a.force)
    print(f"scrcpy-server v{SCRCPY_VERSION}:")
    fetch(f"https://github.com/Genymobile/scrcpy/releases/download/v{SCRCPY_VERSION}/"
          f"scrcpy-server-v{SCRCPY_VERSION}", SCRCPY / "scrcpy-server", a.force)
    (SCRCPY / "scrcpy-server.version").write_text(SCRCPY_VERSION)
    print(f"three.js r{THREE_VERSION.split('.')[1]}:")
    for rel, url in THREE_FILES.items():
        fetch(url, VENDOR / rel, a.force)
    print("\nListo. Siguiente paso:  python run.py")


if __name__ == "__main__":
    sys.exit(main())
