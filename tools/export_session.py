from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.config import RECORDINGS_DIR, load_config
from mocap.enhancer import PoseEnhancer
from mocap.export import load_session, write_bvh
from mocap.retarget import Retargeter
from mocap.skeleton import BONE_NAMES
from mocap.synthetic import fake_pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--scale", type=float, help="100 = cm (Mixamo), 1 = metres")
    ap.add_argument("--reprocess", action="store_true")
    ap.add_argument("--min-cutoff", type=float)
    ap.add_argument("--beta", type=float)
    ap.add_argument("--foot-lock", action="store_true")
    ap.add_argument("--root", choices=["off", "xy", "xyz"])
    a = ap.parse_args()
    path = Path(a.session) if Path(a.session).exists() else RECORDINGS_DIR / a.session
    cfg = load_config()
    d = load_session(path)
    t, root, rot = d["t"], d["root"], d["rot"]
    bones = [str(b) for b in d["bones"]] if "bones" in d else None
    if a.reprocess:
        if a.min_cutoff:
            cfg.enhancer.min_cutoff = a.min_cutoff
        if a.beta is not None:
            cfg.enhancer.beta = a.beta
        cfg.retarget.foot_lock = a.foot_lock
        if a.root:
            cfg.retarget.root_motion = a.root
        enh = PoseEnhancer(cfg.enhancer)
        rt = Retargeter(cfg.retarget, cfg.pose.mirror, cfg.hands)
        if rt.calibration:
            enh.set_bone_lengths(rt.calibration.limb_lengths)
        roots, rots = [], []
        for i in range(len(t)):
            w, c = enh.process(d["world_raw"][i], d["conf"][i], float(t[i]))
            pose = fake_pose(w, float(t[i]))
            pose.conf, pose.image_lm = c, d["image_lm"][i]
            hands = None
            if "hands" in d:
                hands = {s: d["hands"][i, k] for k, s in enumerate(("Left", "Right"))
                         if not np.isnan(d["hands"][i, k, 0, 0])}
            fr = rt.process(pose, 4 / 3, hands)
            roots.append(fr.root)
            rots.append(np.stack([fr.rotations[b] for b in BONE_NAMES]))
        root, rot = np.array(roots), np.array(rots)
        bones = BONE_NAMES
    out = Path(a.out) if a.out else path.with_name(path.stem + ("_reproc" if a.reprocess else "") + ".bvh")
    write_bvh(out, t, root, rot, a.fps or cfg.export.bvh_fps, a.scale or cfg.export.bvh_scale, bones)
    print("BVH:", out, f"({len(t)} source frames)")


if __name__ == "__main__":
    main()
