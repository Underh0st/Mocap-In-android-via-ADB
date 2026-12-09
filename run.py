from __future__ import annotations

import argparse
import logging
import sys

from mocap.config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description="MoCap ADB — motion capture con la cámara del móvil")
    ap.add_argument("--config", help="ruta a config.json")
    ap.add_argument("--source", choices=["scrcpy", "screenrecord", "webcam", "file"])
    ap.add_argument("--serial", help="serial ADB del teléfono")
    ap.add_argument("--file", help="vídeo de prueba (implica --source file)")
    ap.add_argument("--webcam", type=int, help="índice de webcam (implica --source webcam)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270])
    ap.add_argument("--front", action="store_true", help="usar la cámara frontal")
    ap.add_argument("--model", choices=["lite", "full", "heavy"])
    ap.add_argument("--port", type=int)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--start", action="store_true", help="arrancar la captura al iniciar")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(name)-12s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(a.config)
    c = cfg.capture
    if a.source:
        c.source = a.source
    if a.serial:
        c.serial = a.serial
    if a.file:
        c.source, c.file_path = "file", a.file
    if a.webcam is not None:
        c.source, c.webcam_index = "webcam", a.webcam
    if a.rotate is not None:
        c.rotate = a.rotate
    if a.front:
        c.camera_facing = "front"
    if a.model:
        cfg.pose.model = a.model
    if a.port:
        cfg.ui.port = a.port
    if a.no_browser:
        cfg.ui.open_browser = False

    from mocap.ui import serve
    serve(cfg, autostart=a.start)


if __name__ == "__main__":
    sys.exit(main())
