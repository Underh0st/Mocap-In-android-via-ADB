from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.bridge import Bridge
from mocap.config import EnhancerCfg, RetargetCfg, load_config
from mocap.enhancer import PoseEnhancer
from mocap.export import SessionRecorder
from mocap.retarget import Retargeter
from mocap.synthetic import animated, fake_pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0, help="0 = infinito (sin --take)")
    ap.add_argument("--take", action="store_true", help="grabar una toma de 6 s y salir")
    ap.add_argument("--noise", type=float, default=0.01, help="ruido gaussiano (m) para probar el enhancer")
    a = ap.parse_args()
    cfg = load_config()
    bridge = Bridge(True, cfg.bridge.udp_targets)
    enh = PoseEnhancer(EnhancerCfg(mlp=False))
    rt = Retargeter(RetargetCfg(root_motion="off"))
    rt.calibration = None
    rec = SessionRecorder()
    duration = 6.0 if a.take else (a.seconds or float("inf"))
    if a.take:
        rec.start()
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    n = 0
    print(f"Enviando pose sintética por UDP a {cfg.bridge.udp_targets} … (Ctrl+C para salir)")
    try:
        while True:
            t = time.perf_counter() - t0
            if t > duration:
                break
            raw = animated(t)
            noisy = raw + rng.normal(0, a.noise, raw.shape)
            world, conf = enh.process(noisy, np.ones(33), t)
            pose = fake_pose(world, t)
            pose.world_raw = noisy
            frame = rt.process(pose, 4 / 3)
            bridge.send_pose(frame.to_message(include_joints=False))
            rec.add(pose, frame)
            n += 1
            time.sleep(max(0.0, (n / 30.0) - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    if a.take:
        npz, bvh = rec.stop(name="demo_synthetic", fps=30, scale=cfg.export.bvh_scale)
        print("Toma guardada:", npz, bvh)
    bridge.close()


if __name__ == "__main__":
    main()
