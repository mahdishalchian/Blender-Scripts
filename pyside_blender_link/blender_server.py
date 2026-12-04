"""
Blender side of the PySide <-> Blender live link.

Run this inside Blender (Text Editor -> Run Script). Blender 3.0+.
It opens a small TCP server on 127.0.0.1:5005 in a background thread.
Incoming messages are queued and applied on Blender's main thread via
bpy.app.timers, so bpy is never touched from another thread.

Messages from PySide (one JSON object per line):
    {"object": "Cube", "prop": "location", "index": 2, "value": 1.5}
    {"object": "Cube", "prop": "hide_viewport", "value": true}
    {"type": "config", "histogram_source": "camera"}   # "viewport", "render"

Messages to PySide:
    a frame = one JSON header line, followed by exactly "bytes" raw bytes:
        {"type": "frame", "source": "camera", "method": "offscreen",
         "width": 512, "height": 288, "source_width": 512, "source_height": 288,
         "bytes": 442368, "warning": ""}\n<width*height*3 bytes, RGB8, top row first>
    The image is display-referred (after view transform, look, exposure...),
    i.e. what you see. PySide computes all scopes (histogram, waveform,
    vectorscope, ...) from it, so Blender does very little work.
    {"type": "status", "source": "camera", "warning": "Scene has no camera"}

Image sources
-----------------
"camera" (default) - live: only the scene camera's frame, no overlays,
    gizmos or UI, colour-managed (view transform, look, exposure, gamma,
    curves), using the main 3D viewport's shading (Solid / Material
    Preview / Rendered with EEVEE or Workbench). Rendered off-screen, so
    the viewport itself can show anything; overlays are hidden only for
    that off-screen draw.
"viewport" - live: the main 3D viewport as you see it (overlays included),
    rendered off-screen from the viewport's own view.
"render" - the final F12 output (Render Result, after compositing), for any
    engine. Updates after every render, and live while Color Management
    settings (exposure, view transform, look, curves...) change.

Blender's Python API cannot read Cycles' viewport image, so "camera" and
"viewport" are not available for Rendered shading with Cycles: use
"render" (or Material Preview) there.

Run the script again to restart the server; run stop() to stop it.
"""

import json
import math
import os
import queue
import select
import socket
import tempfile
import threading
import time

import bpy
import gpu
import numpy as np

HOST = "127.0.0.1"
PORT = 5005
TIMER_INTERVAL = 0.01  # seconds (~100 updates/s max)

HISTOGRAM_SOURCE = "camera"  # "camera", "viewport" or "render" (PySide can change it)
HISTOGRAM_RATE = 15  # live frames per second (max)
RESOLUTION = 512  # long side of the image sent to PySide (and of off-screen renders)
IDLE_REFRESH = 1.0  # re-render at least this often (seconds), e.g. for EEVEE sampling
RENDER_RESULT_RATE = 5  # Cycles render-result histograms per second (max)

# Engines that can be drawn off-screen in "Rendered" shading.
OFFSCREEN_ENGINES = {"BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"}

_KEY = "_pyside_live_link"


def _main_view3d():
    """(window, area, region, space) of the largest 3D viewport, or None."""
    best = None
    wm = bpy.context.window_manager
    for window in wm.windows if wm else ():
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            if best is None or area.width * area.height > best[1].width * best[1].height:
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                if region is not None:
                    best = (window, area, region, area.spaces.active)
    return best


class PixelReader:
    """Reads RGBA8 pixels of the active framebuffer into a numpy array."""

    def __init__(self):
        self.buf = None
        self.size = 0

    def read(self, x, y, w, h):
        n = w * h * 4
        if self.size != n:
            # 1-D buffer: numpy can view it directly (multi-dim ones it can't)
            self.buf = gpu.types.Buffer("UBYTE", n)
            self.size = n
        fb = gpu.state.active_framebuffer_get()
        fb.read_color(x, y, w, h, 4, 0, "UBYTE", data=self.buf)
        try:
            arr = np.frombuffer(self.buf, dtype=np.uint8)
        except (TypeError, BufferError):
            arr = np.array(self.buf.to_list(), dtype=np.uint8)
        return arr.reshape(-1, 4)


class LiveLinkServer:
    def __init__(self, host=HOST, port=PORT):
        self.host = host
        self.port = port
        self.queue = queue.Queue()
        self.running = False
        self.sock = None
        self.thread = None
        # outgoing data (latest histogram/status), shared with client threads
        self.out_lock = threading.Lock()
        self.out_msg = None
        self.out_version = 0
        # histogram state (main thread only)
        self.source = HISTOGRAM_SOURCE
        self.reader = PixelReader()
        self.offscreen = None
        self.dirty = True  # scene changed -> re-render
        self.signature = None  # view/shading settings of the last render
        self.render_done = False  # an F12 render finished
        self.cm_signature = None  # colour management of the last render result
        self.last_hist = 0.0
        self.last_status = None
        self.temp_png = os.path.join(tempfile.gettempdir(), f"livelink_hist_{os.getpid()}.png")

    # ================= network threads (no bpy here!) =================
    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))
        self.sock.listen(5)
        self.sock.settimeout(0.5)
        self.running = True
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()

        bpy.app.timers.register(self._tick, persistent=True)
        bpy.app.handlers.depsgraph_update_post.append(self._mark_dirty)
        bpy.app.handlers.frame_change_post.append(self._mark_dirty)
        bpy.app.handlers.render_complete.append(self._mark_rendered)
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
                # incoming: property updates / config from PySide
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

                # outgoing: newest histogram/status, if it changed
                with self.out_lock:
                    version, msg = self.out_version, self.out_msg
                if msg is not None and version != sent_version:
                    try:
                        conn.sendall(msg)
                    except OSError:
                        break
                    sent_version = version
        print("[LiveLink] client disconnected")

    def _send(self, payload):
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        with self.out_lock:
            self.out_msg = data
            self.out_version += 1

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        if bpy.app.timers.is_registered(self._tick):
            bpy.app.timers.unregister(self._tick)
        for handlers, func in (
            (bpy.app.handlers.depsgraph_update_post, self._mark_dirty),
            (bpy.app.handlers.frame_change_post, self._mark_dirty),
            (bpy.app.handlers.render_complete, self._mark_rendered),
        ):
            if func in handlers:
                handlers.remove(func)
        if self.offscreen is not None:
            self.offscreen.free()
            self.offscreen = None
        if os.path.exists(self.temp_png):
            os.remove(self.temp_png)
        print("[LiveLink] stopped")

    # ================= main thread (safe to use bpy) =================
    def _mark_dirty(self, *_args):
        self.dirty = True

    def _mark_rendered(self, *_args):
        self.render_done = True  # may run off the main thread: only set a flag

    def _tick(self):
        if not self.running:
            return None  # unregister timer

        # 1) apply incoming messages, keeping only the latest per target
        latest = {}
        while True:
            try:
                msg = self.queue.get_nowait()
            except queue.Empty:
                break
            key = (msg.get("type"), msg.get("object"), msg.get("prop"), msg.get("index"))
            latest[key] = msg
        if latest:
            for msg in latest.values():
                try:
                    self._apply(msg)
                except Exception as e:  # keep the timer alive
                    print(f"[LiveLink] failed to apply {msg}: {e}")
            self._redraw()

        # 2) histogram
        try:
            self._histogram_tick()
        except Exception as e:
            self._status(f"histogram failed: {e}")

        return TIMER_INTERVAL

    def _apply(self, msg):
        if msg.get("type") == "config":
            source = msg.get("histogram_source")
            if source in ("camera", "viewport", "render"):
                self.source = source
                self.dirty = True
                self.signature = None
                self.cm_signature = None
                self.last_status = None
            return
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

    def _status(self, warning):
        """Send a 'no histogram' status, but only when it changes."""
        if warning != self.last_status:
            self.last_status = warning
            self._send({"type": "status", "source": self.source, "warning": warning})

    def _publish(self, px, w, h, method, warning=""):
        """px: (w*h, 4) uint8 RGBA, bottom row first (OpenGL / bpy order)."""
        self.last_status = None
        image = px.reshape(h, w, 4)[::-1, :, :3]  # top row first, drop alpha
        step = max(1, math.ceil(max(w, h) / RESOLUTION))
        if step > 1:  # pick pixels (no averaging: keeps clipped values intact)
            image = image[::step, ::step]
        image = np.ascontiguousarray(image)
        data = image.tobytes()
        header = {
            "type": "frame",
            "source": self.source,
            "method": method,
            "width": image.shape[1],
            "height": image.shape[0],
            "source_width": w,
            "source_height": h,
            "bytes": len(data),
            "warning": warning,
        }
        message = (json.dumps(header, separators=(",", ":")) + "\n").encode() + data
        with self.out_lock:
            self.out_msg = message
            self.out_version += 1

    @staticmethod
    def _uses_offscreen(scene, space):
        return space.shading.type != "RENDERED" or scene.render.engine in OFFSCREEN_ENGINES

    def _histogram_tick(self):
        if self.source == "render":
            wm = bpy.context.window_manager
            scene = wm.windows[0].scene if wm and wm.windows else bpy.context.scene
            self._render_result_tick(scene)
            return
        view = _main_view3d()
        if view is None:
            self._status("No 3D viewport open")
            return
        window, _area, region, space = view
        scene = window.scene
        if self.source == "camera" and scene.camera is None:
            self._status("Scene has no camera")
            return
        if self._uses_offscreen(scene, space):
            self._offscreen_tick(window, region, space)
        else:
            self._status(
                "Cycles' viewport image can't be read from Python: switch the "
                "histogram to Render (F12 output) or use Material Preview."
            )

    # ---------- live off-screen render (Solid / Material / EEVEE / Workbench) ----------
    def _offscreen_tick(self, window, region, space):
        scene, view_layer = window.scene, window.view_layer
        render, shading = scene.render, space.shading
        camera = scene.camera
        rv3d = space.region_3d

        signature = (
            self.source, render.engine, shading.type, shading.studio_light,
            shading.use_scene_lights, shading.use_scene_world,
            shading.use_scene_lights_render, shading.use_scene_world_render,
            shading.studiolight_intensity, shading.studiolight_rotate_z,
            shading.light, shading.color_type, space.overlay.show_overlays,
        )
        if self.source == "camera":
            signature += (camera.name, render.resolution_x, render.resolution_y,
                          render.pixel_aspect_x, render.pixel_aspect_y)
        else:  # viewport: navigating changes the view, not the scene
            signature += (region.width, region.height,
                          tuple(map(tuple, rv3d.view_matrix)),
                          tuple(map(tuple, rv3d.window_matrix)))

        now = time.perf_counter()
        if signature != self.signature:
            self.signature = signature
            self.dirty = True
        if not self.dirty and now - self.last_hist < IDLE_REFRESH:
            return
        if now - self.last_hist < 1.0 / HISTOGRAM_RATE:
            return
        self.dirty = False
        self.last_hist = now

        if self.source == "camera":
            aspect = (render.resolution_x * render.pixel_aspect_x) / (
                render.resolution_y * render.pixel_aspect_y
            )
            view_matrix = camera.matrix_world.inverted()
            projection = camera.calc_matrix_camera(
                view_layer.depsgraph,
                x=render.resolution_x,
                y=render.resolution_y,
                scale_x=render.pixel_aspect_x,
                scale_y=render.pixel_aspect_y,
            )
        else:
            aspect = region.width / max(1, region.height)
            view_matrix = rv3d.view_matrix.copy()
            projection = rv3d.window_matrix.copy()

        if aspect >= 1:
            w, h = RESOLUTION, max(1, round(RESOLUTION / aspect))
        else:
            w, h = max(1, round(RESOLUTION * aspect)), RESOLUTION
        if self.offscreen is None or (self.offscreen.width, self.offscreen.height) != (w, h):
            if self.offscreen is not None:
                self.offscreen.free()
            self.offscreen = gpu.types.GPUOffScreen(w, h)

        # Off-screen drawing still draws the viewport overlays (grid,
        # outlines, ...) when they are enabled: hide them for the camera.
        hide_overlays = self.source == "camera" and space.overlay.show_overlays
        if hide_overlays:
            space.overlay.show_overlays = False
        try:
            self.offscreen.draw_view3d(
                scene, view_layer, space, region, view_matrix, projection,
                do_color_management=True,
            )
        finally:
            if hide_overlays:
                space.overlay.show_overlays = True

        with self.offscreen.bind():
            px = self.reader.read(0, 0, w, h)
        self._publish(px, w, h, "offscreen")

    # ---------- final F12 output (Render Result), current colour management ----------
    @staticmethod
    def _color_management_signature(scene):
        vs, ds = scene.view_settings, scene.display_settings
        sig = [ds.display_device, vs.view_transform, vs.look, vs.exposure, vs.gamma,
               vs.use_curve_mapping]
        if vs.use_curve_mapping:
            cm = vs.curve_mapping
            sig += [tuple(cm.black_level), tuple(cm.white_level)]
            sig += [tuple(tuple(p.location) for p in c.points) for c in cm.curves]
        return tuple(sig)

    def _render_result_tick(self, scene):
        if getattr(bpy.app, "is_job_running", lambda _t: False)("RENDER"):
            return  # wait until the render has finished
        now = time.perf_counter()
        if now - self.last_hist < 1.0 / RENDER_RESULT_RATE:
            return
        cm = self._color_management_signature(scene)
        if not self.render_done and cm == self.cm_signature:
            return

        result = bpy.data.images.get("Render Result")
        if result is None:
            self._status("No render yet: press F12")
            self.cm_signature = cm
            return
        self.last_hist = now
        self.render_done = False
        self.cm_signature = cm

        # Save the render with the scene's current colour management as an
        # 8-bit PNG (= display values), then read it back. The output
        # format is switched only for this save and restored right after.
        settings = scene.render.image_settings
        keys = ("file_format", "color_mode", "color_depth", "compression", "color_management")
        saved = {k: getattr(settings, k) for k in keys if hasattr(settings, k)}
        try:
            settings.file_format = "PNG"
            settings.color_mode = "RGBA"
            settings.color_depth = "8"
            settings.compression = 0
            if "color_management" in saved:
                settings.color_management = "FOLLOW_SCENE"
            result.save_render(self.temp_png, scene=scene)
        except RuntimeError:
            self._status("No render yet: press F12")
            return
        finally:
            for k, v in saved.items():
                setattr(settings, k, v)

        image = bpy.data.images.load(self.temp_png, check_existing=False)
        try:
            w, h = image.size
            pixels = np.empty(w * h * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
        finally:
            bpy.data.images.remove(image)
        px = (pixels * 255.0 + 0.5).astype(np.uint8).reshape(-1, 4)
        self._publish(px, w, h, "render_result")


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
