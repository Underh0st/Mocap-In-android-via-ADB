from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading

log = logging.getLogger("bridge")


class UdpSender:
    def __init__(self, targets: list[str]):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.targets = []
        for t in targets:
            host, _, port = t.rpartition(":")
            self.targets.append((host or "127.0.0.1", int(port)))

    def send(self, payload: bytes):
        for addr in self.targets:
            try:
                self.sock.sendto(payload, addr)
            except OSError:
                pass

    def close(self):
        self.sock.close()


class WebSocketHub:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: dict = {}
        self._lock = threading.Lock()

    def attach_loop(self, loop):
        self.loop = loop

    @property
    def count(self) -> int:
        return len(self.clients)

    async def serve(self, ws):
        slot = [None, asyncio.Event(), []]
        with self._lock:
            self.clients[ws] = slot
        try:
            while not ws.closed:
                await slot[1].wait()
                slot[1].clear()
                events, slot[2] = slot[2], []
                for ev in events:
                    await ws.send_str(ev)
                data, slot[0] = slot[0], None
                if data is not None:
                    await ws.send_str(data)
        except (ConnectionResetError, RuntimeError):
            pass
        finally:
            with self._lock:
                self.clients.pop(ws, None)

    def publish(self, msg: dict):
        if not self.clients or self.loop is None:
            return
        data = json.dumps(msg, separators=(",", ":"))
        self.loop.call_soon_threadsafe(self._deliver, data, msg.get("type") != "pose")

    def _deliver(self, data: str, is_event: bool):
        with self._lock:
            for slot in self.clients.values():
                if is_event:
                    slot[2].append(data)
                else:
                    slot[0] = data
                slot[1].set()


class Bridge:
    def __init__(self, udp_enabled: bool, udp_targets: list[str]):
        self.udp = UdpSender(udp_targets) if udp_enabled else None
        self.ws = WebSocketHub()
        self.frame_no = 0

    def send_pose(self, frame_msg: dict):
        self.frame_no += 1
        msg = {"v": 1, "type": "pose", "f": self.frame_no, **frame_msg}
        self.ws.publish(msg)
        if self.udp:
            light = {k: v for k, v in msg.items() if k != "joints"}
            self.udp.send(json.dumps(light, separators=(",", ":")).encode())

    def send_event(self, kind: str, **data):
        msg = {"v": 1, "type": kind, **data}
        self.ws.publish(msg)
        if self.udp:
            self.udp.send(json.dumps(msg, separators=(",", ":")).encode())

    def close(self):
        if self.udp:
            self.udp.close()
