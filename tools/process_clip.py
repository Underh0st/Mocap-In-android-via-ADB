from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.clip import ClipProcessor
from mocap.config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract motion from a video clip")
    ap.add_argument("video")
    ap.add_argument("--name")
    ap.add_argument("--model", choices=["lite", "full", "heavy"])
    ap.add_argument("--rotate", choices=["auto", "0", "90", "180", "270"])
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--calibration", choices=["auto", "tpose", "saved", "none"])
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--no-segmentation", action="store_true")
    ap.add_argument("--no-foot-lock", action="store_true")
    ap.add_argument("--root", choices=["off", "xy", "xyz"])
    ap.add_argument("--smoothing", type=float, help="min cutoff in Hz (lower = smoother)")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--no-unity", action="store_true")
    ap.add_argument("--no-fbx", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(name)-8s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    c = cfg.clip
    c.preview = False
    if a.model:
        c.model = a.model
    if a.rotate:
        c.rotate = a.rotate
    if a.mirror:
        c.mirror = True
    if a.calibration:
        c.calibration = a.calibration
    c.hands = not a.no_hands and c.hands
    c.face = not a.no_face and c.face
    c.segmentation = not a.no_segmentation and c.segmentation
    if a.no_foot_lock:
        c.foot_lock = False
    if a.root:
        c.root_motion = a.root
    if a.smoothing:
        c.min_cutoff = a.smoothing
    if a.start is not None:
        c.start_s = a.start
    if a.end is not None:
        c.end_s = a.end
    if a.no_unity:
        c.export_unity = False
    if a.no_fbx:
        c.export_fbx = False

    last = {"phase": None}

    def progress(p):
        if p["phase"] != last["phase"]:
            last["phase"] = p["phase"]
            print(f"\n[{p['phase']}] {p.get('message', '')}", flush=True)
        if p["phase"] == "detect" and p.get("total"):
            eta = p.get("eta")
            sys.stdout.write(f"\r  {p['done']}/{p['total']}  {p['fps']:.1f} fps"
                             + (f"  ~{eta:.0f}s" if eta is not None else "") + "   ")
            sys.stdout.flush()

    proc = ClipProcessor(cfg, on_progress=progress)
    res = proc.run(a.video, a.name)
    print()
    for k, v in res.to_dict().items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
