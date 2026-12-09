import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "dist"
out.mkdir(exist_ok=True)
zip_path = shutil.make_archive(str(out / "mocap_live"), "zip", ROOT / "blender_addon", "mocap_live")
print("Addon:", zip_path)
