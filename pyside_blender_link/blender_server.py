"""
Blender side of the PySide <-> Blender live link.

Run this inside Blender (Text Editor -> Run Script).
It opens a small TCP server on 127.0.0.1:5005 in a background thread.
Incoming messages are queued and applied on Blender's main thread via
bpy.app.timers, so bpy is never touched from another thread.

Message format (one JSON object per line):
    {"object": "Cube", "prop": "location", "index": 2, "value": 1.5}
    {"object": "Cube", "prop": "rotation_euler", "index": 2, "value": 0.78}
    {"object": "Cube", "prop": "hide_viewport", "value": true}

Run the script again to restart the server; run stop() to stop it.
"""

import json
import queue
import socket
import threading

import bpy

HOST = "127.0.0.1"
PORT = 5005
TIMER_INTERVAL = 0.01  # seconds (~100 updates/s max)

_KEY = "_pyside_live_link"


class LiveLinkServer:
    def __init__(self, host=HOST, port=PORT):
        self.host = host
        self.port = port
        self.queue = queue.Queue()
        self.running = False
        self.sock = None
        self.thread = None

    # ---------- network thread (no bpy here!) ----------
    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))
        self.sock.listen(5)
        self.sock.settimeout(0.5)
        self.running = True
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()
        bpy.app.timers.register(self._apply_pending, persistent=True)
        print(f"[LiveLink] listening on {self.host}:{self.port}")

    def _accept_loop(self):
        while self.running:
            try:
                conn, addr = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            print(f"[LiveLink] client connected: {addr}")
            threading.Thread(target=self._client_loop, args=(conn,), daemon=True).start()

    def _client_loop(self, conn):
        conn.settimeout(0.5)
        buf = b""
        with conn:
            while self.running:
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        try:
                            self.queue.put(json.loads(line))
                        except json.JSONDecodeError as e:
                            print(f"[LiveLink] bad message: {e}")
        print("[LiveLink] client disconnected")

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        if bpy.app.timers.is_registered(self._apply_pending):
            bpy.app.timers.unregister(self._apply_pending)
        print("[LiveLink] stopped")

    # ---------- main thread (safe to use bpy) ----------
    def _apply_pending(self):
        if not self.running:
            return None  # unregister timer

        # Drain queue, keep only the latest value per (object, prop, index)
        latest = {}
        while True:
            try:
                msg = self.queue.get_nowait()
            except queue.Empty:
                break
            key = (msg.get("object"), msg.get("prop"), msg.get("index"))
            latest[key] = msg

        if latest:
            for msg in latest.values():
                try:
                    self._apply(msg)
                except Exception as e:  # keep the timer alive
                    print(f"[LiveLink] failed to apply {msg}: {e}")
            self._redraw()

        return TIMER_INTERVAL

    @staticmethod
    def _apply(msg):
        obj = bpy.data.objects.get(msg["object"])
        if obj is None:
            return
        prop = msg["prop"]
        value = msg["value"]
        index = msg.get("index")
        if index is None:
            setattr(obj, prop, value)
        else:
            getattr(obj, prop)[index] = value

    @staticmethod
    def _redraw():
        wm = bpy.context.window_manager
        if wm is None:
            return
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()


def start():
    stop()
    server = LiveLinkServer()
    server.start()
    bpy.app.driver_namespace[_KEY] = server


def stop():
    old = bpy.app.driver_namespace.pop(_KEY, None)
    if old is not None:
        old.stop()


if __name__ == "__main__":
    start()
