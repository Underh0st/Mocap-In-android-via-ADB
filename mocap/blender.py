from __future__ import annotations

import glob
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import ROOT

log = logging.getLogger("blender")

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_CACHE: dict = {}


def _candidates() -> list[str]:
    out = []
    if os.environ.get("BLENDER"):
        out.append(os.environ["BLENDER"])
    w = shutil.which("blender")
    if w:
        out.append(w)
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
            out += sorted(glob.glob(os.path.join(base, "Blender Foundation", "Blender*", "blender.exe")),
                          reverse=True)
        steam = os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Steam", "steamapps", "common",
                             "Blender", "blender.exe")
        out.append(steam)
    elif sys.platform == "darwin":
        out.append("/Applications/Blender.app/Contents/MacOS/Blender")
    else:
        out += ["/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender",
                "/var/lib/flatpak/exports/bin/org.blender.Blender",
                os.path.expanduser("~/.local/share/flatpak/exports/bin/org.blender.Blender")]
        out += sorted(glob.glob("/opt/blender*/blender"), reverse=True)
        out += sorted(glob.glob(os.path.expanduser("~/blender*/blender")), reverse=True)
    return out


def find_blender(configured: str = "") -> str | None:
    if configured and os.path.isfile(configured):
        return configured
    if "path" not in _CACHE:
        _CACHE["path"] = next((c for c in _candidates() if c and os.path.isfile(c)), None)
    return _CACHE["path"]


def bvh_to_fbx(bvh: Path, fbx: Path | None = None, blender: str | None = None,
               timeout: float = 300.0) -> Path:
    blender = blender or find_blender()
    if not blender:
        raise RuntimeError("Blender not found (install it or set the BLENDER environment variable)")
    bvh = Path(bvh)
    fbx = Path(fbx) if fbx else bvh.with_suffix(".fbx")
    script = ROOT / "tools" / "bvh_to_fbx.py"
    cmd = [blender, "--background", "--factory-startup", "--python", str(script), "--",
           str(bvh), str(fbx)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                         creationflags=_NO_WINDOW, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not fbx.exists():
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("Blender failed to export the FBX: " + " | ".join(tail))
    return fbx
