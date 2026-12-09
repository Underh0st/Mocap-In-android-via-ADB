from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.capture_adb import CaptureManager
from mocap.config import load_config
from mocap.pipeline import MocapPipeline
from mocap.segmentation import Segmenter


def frames_from(args, cfg):
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"No se pudo leer {args.image}")
        for i in range(args.frames):
            M = np.float32([[1, 0, np.sin(i / 7) * 3], [0, 1, 0]])
            yield cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE), time.perf_counter()
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        n = 0
        while n < args.frames:
            ok, img = cap.read()
            if not ok:
                break
            n += 1
            yield img, time.perf_counter()
    else:
        cm = CaptureManager(cfg.capture)
        cm.start()
        n, t_end = 0, time.time() + 30
        try:
            while n < args.frames and time.time() < t_end:
                f = cm.get_frame(1.0)
                if f is not None:
                    n += 1
                    yield f.image, f.t_capture
        finally:
            print("captura:", cm.status)
            cm.stop()


def stats(v):
    a = np.array(v)
    return {"mean": round(float(a.mean()), 2), "p50": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2)} if len(a) else {}


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--video")
    g.add_argument("--live", action="store_true")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--model", choices=["lite", "full", "heavy"])
    ap.add_argument("--no-seg", action="store_true")
    ap.add_argument("--save", help="guarda la vista previa del último frame")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config()
    cfg.ui.open_browser = False
    cfg.bridge.udp_enabled = False
    if a.model:
        cfg.pose.model = a.model
    if a.no_seg:
        cfg.segmentation.enabled = False
    p = MocapPipeline(cfg)
    t = time.perf_counter()
    p._init_models()
    print(f"Modelos cargados en {time.perf_counter() - t:.2f}s  (pose={cfg.pose.model}, "
          f"seg={'off' if a.no_seg else cfg.segmentation.model})")

    T = {"decode->start": [], "segmentation": [], "pose+enhancer": [], "retarget": [], "serialize": [], "total": []}
    detected = 0
    last = None
    for i, (img, t_cap) in enumerate(frames_from(a, cfg)):
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        s = cfg.pose.max_input_dim / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ts = int(t0 * 1000) + i
        mask = p.segmenter.compute(img, ts, p._pose_mask)
        inp = p.segmenter.apply(img, mask)
        t1 = time.perf_counter()
        sampler = (lambda lm, m=mask: Segmenter.sample(m, lm)) if mask is not None else None
        pose = p.engine.process(inp, ts, t0, sampler)
        t2 = time.perf_counter()
        frame = None
        if pose is not None:
            detected += 1
            frame = p.retarget.process(pose, img.shape[1] / img.shape[0])
        t3 = time.perf_counter()
        if frame is not None:
            json.dumps(frame.to_message())
        t4 = time.perf_counter()
        if i >= 10:
            T["decode->start"].append((t0 - t_cap) * 1000)
            T["segmentation"].append((t1 - t0) * 1000)
            T["pose+enhancer"].append((t2 - t1) * 1000)
            T["retarget"].append((t3 - t2) * 1000)
            T["serialize"].append((t4 - t3) * 1000)
            T["total"].append((t4 - t0) * 1000)
        last = (img, mask, pose, frame)

    n = len(T["total"])
    res = {k: stats(v) for k, v in T.items()}
    res["frames"] = n
    res["detected_ratio"] = round(detected / max(1, n + 10), 3)
    res["max_fps_processing"] = round(1000 / res["total"]["mean"], 1) if n else 0
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        print(f"\n{'etapa':<16}{'media':>9}{'p50':>9}{'p95':>9}   (ms)")
        for k in T:
            s = res[k]
            if s:
                print(f"{k:<16}{s['mean']:>9}{s['p50']:>9}{s['p95']:>9}")
        print(f"\nframes={n}  persona detectada={res['detected_ratio'] * 100:.0f}%  "
              f"FPS máx. de procesamiento={res['max_fps_processing']}")
    if a.save and last:
        img, mask, pose, frame = last
        p.preview_mode = "overlay"
        p._render_preview(img, mask, pose)
        Path(a.save).write_bytes(p.preview_jpeg)
        print("vista previa guardada en", a.save)
        if frame is not None:
            print("calidad:", round(frame.quality, 1), " root:", np.round(frame.root, 3).tolist())
    p.engine.close()
    p.segmenter.close()


if __name__ == "__main__":
    main()
