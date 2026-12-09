from __future__ import annotations

import asyncio
import logging
import re
import webbrowser
from pathlib import Path

from aiohttp import WSMsgType, web

from .capture_adb import find_adb, find_scrcpy_server, list_devices
from .config import CHARACTERS_DIR, CLIPS_DIR, RECORDINGS_DIR, WEB_DIR, Config
from .pipeline import MocapPipeline

log = logging.getLogger("ui")

LIVE_KEYS = {"segmentation", "enhancer", "retarget", "pose", "hands", "face", "ui", "export"}


def _inside(base: Path, name: str) -> Path:
    path = (base / Path(str(name)).name).resolve()
    if path.parent != base.resolve() or not path.is_file():
        raise web.HTTPNotFound()
    return path


def build_app(cfg: Config, pipeline: MocapPipeline) -> web.Application:
    app = web.Application(client_max_size=8 * 2 ** 20)
    CLIPS_DIR.mkdir(exist_ok=True)
    routes = web.RouteTableDef()

    @routes.get("/")
    async def index(_req):
        return web.FileResponse(WEB_DIR / "index.html")

    @routes.get("/api/status")
    async def status(_req):
        return web.json_response(pipeline.status())

    @routes.get("/api/devices")
    async def devices(_req):
        loop = asyncio.get_running_loop()
        adb = await loop.run_in_executor(None, find_adb, cfg.capture.adb_path)
        devs = await loop.run_in_executor(None, list_devices, adb) if adb else []
        server, version = await loop.run_in_executor(
            None, find_scrcpy_server, cfg.capture.scrcpy_server, cfg.capture.scrcpy_version)
        return web.json_response({"adb": adb, "devices": devs,
                                  "scrcpy_server": server, "scrcpy_version": version})

    @routes.get("/api/config")
    async def get_config(_req):
        return web.json_response(cfg.to_dict())

    @routes.post("/api/config")
    async def set_config(req):
        data = await req.json()
        cfg.update({k: v for k, v in data.items() if k in LIVE_KEYS or k == "capture"})
        if data.get("save"):
            cfg.save()
        return web.json_response(cfg.to_dict())

    @routes.post("/api/start")
    async def start(req):
        data = await req.json() if req.can_read_body else {}
        cfg.update({"capture": data})
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, pipeline.stop)
        pipeline.start()
        return web.json_response({"ok": True})

    @routes.post("/api/stop")
    async def stop(_req):
        await asyncio.get_running_loop().run_in_executor(None, pipeline.stop)
        return web.json_response({"ok": True})

    @routes.post("/api/calibrate")
    async def calibrate(_req):
        pipeline.calibrate()
        return web.json_response({"ok": True})

    @routes.post("/api/preview_mode")
    async def preview_mode(req):
        pipeline.preview_mode = (await req.json()).get("mode", "overlay")
        return web.json_response({"ok": True})

    @routes.post("/api/record/start")
    async def rec_start(_req):
        pipeline.start_recording()
        return web.json_response({"ok": True})

    @routes.post("/api/record/stop")
    async def rec_stop(_req):
        npz, bvh = await asyncio.get_running_loop().run_in_executor(None, pipeline.stop_recording)
        return web.json_response({"ok": bool(npz), "npz": npz.name if npz else None,
                                  "bvh": bvh.name if bvh else None})

    def _existing(p: Path):
        return p.name if p.exists() else None

    @routes.get("/api/recordings")
    async def recordings(_req):
        files = sorted(RECORDINGS_DIR.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        return web.json_response([{"name": f.stem, "npz": f.name,
                                   "bvh": _existing(f.with_suffix(".bvh")),
                                   "fbx": _existing(f.with_suffix(".fbx")),
                                   "unity": _existing(f.with_suffix(".mocap.json")),
                                   "size_kb": round(f.stat().st_size / 1024)} for f in files])

    @routes.post("/api/export")
    async def export(req):
        data = await req.json()
        npz = _inside(RECORDINGS_DIR, data.get("file", ""))
        fmt = data.get("format")
        loop = asyncio.get_running_loop()
        try:
            if fmt == "unity":
                from .unity_export import write_unity_clip
                out = await loop.run_in_executor(None, write_unity_clip, npz)
            elif fmt == "fbx":
                from .blender import bvh_to_fbx, find_blender
                bvh = npz.with_suffix(".bvh")
                if not bvh.exists():
                    raise RuntimeError("Falta el BVH de esta toma")
                exe = find_blender(cfg.export.blender_path)
                out = await loop.run_in_executor(None, lambda: bvh_to_fbx(bvh, blender=exe))
            else:
                raise web.HTTPBadRequest(text="formato desconocido")
        except RuntimeError as e:
            return web.json_response({"ok": False, "error": str(e)})
        return web.json_response({"ok": True, "file": out.name})

    @routes.get("/api/blender")
    async def blender(_req):
        from .blender import find_blender
        exe = await asyncio.get_running_loop().run_in_executor(None, find_blender, cfg.export.blender_path)
        return web.json_response({"path": exe})

    @routes.get("/api/clips")
    async def clips(_req):
        from .clip import VIDEO_EXTS, probe

        def scan():
            out = []
            for f in sorted(CLIPS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if f.suffix.lower() not in VIDEO_EXTS or not f.is_file():
                    continue
                item = {"name": f.name, "size_mb": round(f.stat().st_size / 2 ** 20, 1)}
                try:
                    item.update(probe(f))
                except Exception as e:
                    item["error"] = str(e)
                out.append(item)
            return out
        return web.json_response(await asyncio.get_running_loop().run_in_executor(None, scan))

    @routes.post("/api/clips/upload")
    async def clip_upload(req):
        from .clip import VIDEO_EXTS
        reader = await req.multipart()
        field = await reader.next()
        while field is not None and field.name != "file":
            field = await reader.next()
        if field is None or not field.filename:
            raise web.HTTPBadRequest(text="falta el archivo")
        name = Path(field.filename).name
        stem, ext = Path(name).stem, Path(name).suffix.lower()
        if ext not in VIDEO_EXTS:
            raise web.HTTPBadRequest(text=f"formato no soportado: {ext}")
        stem = re.sub(r"[^\w\-]+", "_", stem).strip("_") or "clip"
        dest = CLIPS_DIR / f"{stem}{ext}"
        k = 2
        while dest.exists():
            dest = CLIPS_DIR / f"{stem}_{k}{ext}"
            k += 1
        tmp = dest.with_suffix(dest.suffix + ".part")
        size = 0
        with open(tmp, "wb") as fh:
            while True:
                chunk = await field.read_chunk(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                fh.write(chunk)
        tmp.replace(dest)
        return web.json_response({"ok": True, "name": dest.name, "size_mb": round(size / 2 ** 20, 1)})

    @routes.post("/api/clips/delete")
    async def clip_delete(req):
        path = _inside(CLIPS_DIR, (await req.json()).get("name", ""))
        path.unlink()
        return web.json_response({"ok": True})

    @routes.post("/api/clip/process")
    async def clip_process(req):
        data = await req.json()
        path = _inside(CLIPS_DIR, data.get("name", ""))
        opts = data.get("options") or {}
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, pipeline.process_clip, path, opts)
        except RuntimeError as e:
            return web.json_response({"ok": False, "error": str(e)})
        return web.json_response({"ok": True})

    @routes.post("/api/clip/cancel")
    async def clip_cancel(_req):
        await asyncio.get_running_loop().run_in_executor(None, pipeline.cancel_clip)
        return web.json_response({"ok": True})

    @routes.post("/api/replay")
    async def replay(req):
        data = await req.json()
        path = RECORDINGS_DIR / data["file"]
        if path.parent != RECORDINGS_DIR or not path.exists():
            raise web.HTTPNotFound()
        pipeline.replay(path, loop=bool(data.get("loop")))
        return web.json_response({"ok": True})

    @routes.post("/api/replay/stop")
    async def replay_stop(_req):
        await asyncio.get_running_loop().run_in_executor(None, pipeline.stop_replay)
        return web.json_response({"ok": True})

    @routes.get("/recordings/{name}")
    async def download(req):
        path = (RECORDINGS_DIR / req.match_info["name"]).resolve()
        if path.parent != RECORDINGS_DIR.resolve() or not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Disposition": f'attachment; filename="{path.name}"'})

    @routes.get("/video.mjpg")
    async def mjpeg(req):
        resp = web.StreamResponse(headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache"})
        await resp.prepare(req)
        pipeline.preview_clients += 1
        last = -1
        try:
            while True:
                if pipeline.preview_version != last and pipeline.preview_jpeg:
                    last = pipeline.preview_version
                    jpg = pipeline.preview_jpeg
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(1.0 / 60)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            pipeline.preview_clients -= 1
        return resp

    @routes.get("/ws")
    async def ws_handler(req):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        sender = asyncio.create_task(pipeline.bridge.ws.serve(ws))
        try:
            async for msg in ws:
                if msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            sender.cancel()
        return ws

    @routes.get("/api/characters")
    async def characters(_req):
        out = []
        for f in sorted(CHARACTERS_DIR.rglob("*")):
            if f.suffix.lower() in (".fbx", ".glb", ".gltf") and f.is_file():
                rel = f.relative_to(CHARACTERS_DIR).as_posix()
                out.append({"name": f.parent.name if f.parent != CHARACTERS_DIR else f.stem,
                            "url": "/characters/" + rel, "format": f.suffix[1:].lower()})
        return web.json_response(out)

    routes.static("/static", WEB_DIR)
    CHARACTERS_DIR.mkdir(exist_ok=True)
    routes.static("/characters", CHARACTERS_DIR)
    app.add_routes(routes)

    async def on_startup(_app):
        pipeline.bridge.ws.attach_loop(asyncio.get_running_loop())

    async def on_shutdown(_app):
        pipeline.stop_replay()
        await asyncio.get_running_loop().run_in_executor(None, pipeline.stop)
        pipeline.bridge.close()

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    return app


def serve(cfg: Config, autostart: bool = False):
    pipeline = MocapPipeline(cfg)
    app = build_app(cfg, pipeline)
    url = f"http://{cfg.ui.host}:{cfg.ui.port}/"
    print(f"\n  Panel de MoCap: {url}\n  UDP -> {', '.join(cfg.bridge.udp_targets)}\n")
    if autostart:
        pipeline.start()
    if cfg.ui.open_browser:
        webbrowser.open(url)
    web.run_app(app, host=cfg.ui.host, port=cfg.ui.port, print=None, access_log=None)
