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

It also sends a live histogram of the main 3D viewport back to every
connected client (Blender 3.0+):
    {"type": "histogram", "width": 1280, "height": 720,
     "r": [256 ints], "g": [...], "b": [...], "l": [...]}
The histogram is computed in a POST_PIXEL draw handler, so it updates
whenever the viewport redraws (throttled to HISTOGRAM_RATE per second).

Run the script again to restart the server; run stop() to stop it.
"""

import json
import queue
import select
import socket
import threading
import time

import bpy
import gpu
import numpy as np

HOST = "127.0.0.1"
PORT = 5005
TIMER_INTERVAL = 0.01  # seconds (~100 updates/s max)
HISTOGRAM_RATE = 15  # histograms per second (max)
HISTOGRAM_STEP = 2  # use every Nth pixel (1 = all pixels, higher = faster)

_KEY = "_pyside_live_link"


class LiveLinkServer:
    def __init__(self, host=HOST, port=PORT):
        self.host = host
        self.port = port
        self.queue = queue.Queue()
        self.running = False
        self.sock = None
        self.thread = None
        # outgoing data (latest histogram), shared with the client threads
        self.out_lock = threading.Lock()
        self.out_msg = None
        self.out_version = 0
        # viewport capture
        self.draw_handle = None
        self._last_hist = 0.0
        self._pixels = None
        self._pixels_shape = None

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
        self.draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            self._on_viewport_draw, (), "WINDOW", "POST_PIXEL"
        )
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
        buf = b""
        sent_version = 0
        with conn:
            while self.running:
                # incoming: property updates from PySide
                try:
                    readable, _, _ = select.select([conn], [], [], 0.02)
                except (OSError, ValueError):
                    break
                if readable:
                    try:
                        data = conn.recv(65536)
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

                # outgoing: newest histogram, if it changed since last send
                with self.out_lock:
                    version, msg = self.out_version, self.out_msg
                if msg is not None and version != sent_version:
                    try:
                        conn.sendall(msg)
                    except OSError:
                        break
                    sent_version = version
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
        if self.draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.draw_handle, "WINDOW")
            self.draw_handle = None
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


    # ---------- viewport histogram (draw handler, main thread) ----------
    def _on_viewport_draw(self):
        if not self.running:
            return
        now = time.perf_counter()
        if now - self._last_hist < 1.0 / HISTOGRAM_RATE:
            return
        context = bpy.context
        area, region = context.area, context.region
        if area is None or region is None or area != self._main_view3d(context):
            return
        self._last_hist = now
        try:
            self._publish_histogram(region.width, region.height)
        except Exception as e:
            print(f"[LiveLink] histogram failed: {e}")

    @staticmethod
    def _main_view3d(context):
        """The largest 3D viewport on screen is the one we analyse."""
        screen = context.screen
        if screen is None:
            return None
        areas = [a for a in screen.areas if a.type == "VIEW_3D"]
        return max(areas, key=lambda a: a.width * a.height, default=None)

    def _read_viewport_pixels(self, w, h):
        shape = (h, w, 4)
        if self._pixels_shape != shape:
            self._pixels = gpu.types.Buffer("UBYTE", shape)
            self._pixels_shape = shape
        fb = gpu.state.active_framebuffer_get()
        fb.read_color(0, 0, w, h, 4, 0, "UBYTE", data=self._pixels)
        try:
            arr = np.frombuffer(self._pixels, dtype=np.uint8)
        except TypeError:  # very old builds without buffer protocol
            arr = np.array(self._pixels.to_list(), dtype=np.uint8)
        return arr.reshape(-1, 4)

    def _publish_histogram(self, w, h):
        px = self._read_viewport_pixels(w, h)[::HISTOGRAM_STEP]
        r = px[:, 0].astype(np.uint32)
        g = px[:, 1].astype(np.uint32)
        b = px[:, 2].astype(np.uint32)
        luma = (54 * r + 183 * g + 19 * b) >> 8  # Rec.709 weights, integer math

        def hist(channel):
            return np.bincount(channel, minlength=256)[:256].tolist()

        msg = {
            "type": "histogram",
            "width": w,
            "height": h,
            "r": hist(r),
            "g": hist(g),
            "b": hist(b),
            "l": hist(luma),
        }
        data = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
        with self.out_lock:
            self.out_msg = data
            self.out_version += 1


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
