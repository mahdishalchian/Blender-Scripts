"""
PySide side of the PySide <-> Blender live link: object controls and
colour-grading scopes.

Run with a normal Python that has PySide6 and numpy installed:
    pip install PySide6 numpy
    python pyside_client.py

First run blender_server.py inside Blender.

* Object panel: moving a slider changes the object in Blender immediately.
* Blender sends a small display-referred image; every scope is computed
  from it here (see scopes.py):
    Preview      Normal / Clipping / False Color / Luma + pixel probe (click)
    Histogram    RGB / Luma / Parade, clipping percentages
    Waveform     Luma / RGB / Parade
    RGB Parade   (a second waveform, in Parade mode)
    Vectorscope  zoom, 75 %/100 % targets, skin tone line
    Statistics   min / max / mean / median / clipping
* Source (toolbar):
    Camera       live, only the scene camera's frame, no overlays/gizmos
    Viewport     live, the whole 3D viewport as you see it
    Render (F12) the final render output; follows re-renders and
                 Color Management changes
* Panels can be moved, stacked, floated and closed (View menu brings them
  back); the layout is remembered.
"""

import json
import math
import sys

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSlider,
    QToolBar,
    QWidget,
)

from scopes import (
    Frame,
    HistogramWidget,
    PreviewWidget,
    ScopeHub,
    StatsWidget,
    VectorscopeWidget,
    WaveformWidget,
)

HOST = "127.0.0.1"
PORT = 5005


class LinkedSlider(QWidget):
    """A slider bound to one Blender property (e.g. location[2])."""

    def __init__(self, window, prop, index, minimum, maximum, scale=100, to_blender=None):
        super().__init__()
        self.window = window
        self.prop = prop
        self.index = index
        self.scale = scale  # slider is int, so value = slider / scale
        self.to_blender = to_blender or (lambda v: v)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(minimum * scale), int(maximum * scale))
        self.label = QLabel("0.00")
        self.label.setMinimumWidth(50)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider)
        lay.addWidget(self.label)

        self.slider.valueChanged.connect(self._changed)

    def _changed(self, raw):
        value = raw / self.scale
        self.label.setText(f"{value:.2f}")
        self.window.send(self.prop, self.index, self.to_blender(value))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Blender Live Link – Scopes")
        self.setDockNestingEnabled(True)
        self.hub = ScopeHub()

        # ---- network
        self.socket = QTcpSocket(self)
        self.socket.stateChanged.connect(self._state_changed)
        self.socket.readyRead.connect(self._on_ready_read)
        self.rx = bytearray()
        self.pending_header = None  # frame header waiting for its pixel bytes

        # ---- toolbar: connection + source
        self.status = QLabel("disconnected")
        connect_btn = QPushButton("Connect")
        connect_btn.clicked.connect(self.connect_to_blender)
        self.source_box = QComboBox()
        self.source_box.addItem("Camera", "camera")
        self.source_box.addItem("Viewport", "viewport")
        self.source_box.addItem("Render (F12)", "render")
        self.source_box.currentIndexChanged.connect(self._send_config)
        self.frame_info = QLabel("")
        toolbar = QToolBar("Connection")
        toolbar.setObjectName("toolbar")
        toolbar.setMovable(False)
        toolbar.addWidget(connect_btn)
        toolbar.addWidget(self.status)
        toolbar.addSeparator()
        toolbar.addWidget(QLabel(" Source "))
        toolbar.addWidget(self.source_box)
        toolbar.addWidget(QLabel("  "))
        toolbar.addWidget(self.frame_info)
        self.addToolBar(toolbar)

        # ---- central: preview
        self.preview = PreviewWidget(self.hub)
        self.setCentralWidget(self.preview)

        # ---- docks
        view_menu = self.menuBar().addMenu("&View")
        self.docks = {}

        def dock(name, widget, area):
            d = QDockWidget(name, self)
            d.setObjectName(name)
            d.setWidget(widget)
            self.addDockWidget(area, d)
            view_menu.addAction(d.toggleViewAction())
            self.docks[name] = d
            return d

        dock("Object", self._make_object_panel(), Qt.LeftDockWidgetArea)
        dock("Statistics", StatsWidget(self.hub), Qt.LeftDockWidgetArea)
        dock("Waveform", WaveformWidget(self.hub, "Luma"), Qt.BottomDockWidgetArea)
        dock("RGB Parade", WaveformWidget(self.hub, "Parade"), Qt.BottomDockWidgetArea)
        dock("Histogram", HistogramWidget(self.hub, "RGB"), Qt.RightDockWidgetArea)
        dock("Vectorscope", VectorscopeWidget(self.hub), Qt.RightDockWidgetArea)
        self.splitDockWidget(self.docks["Waveform"], self.docks["RGB Parade"], Qt.Horizontal)
        self.splitDockWidget(self.docks["Histogram"], self.docks["Vectorscope"], Qt.Vertical)
        view_menu.addSeparator()
        view_menu.addAction("Reset layout", self._reset_layout)
        self._default_state = self.saveState()

        self.resize(1400, 900)
        settings = QSettings("BlenderLiveLink", "Scopes")
        if settings.value("geometry") is not None:
            self.restoreGeometry(settings.value("geometry"))
            self.restoreState(settings.value("state"))
        self.statusBar().showMessage("Run blender_server.py in Blender, then Connect.")

        self.connect_to_blender()

    def _make_object_panel(self):
        panel = QWidget()
        self.obj_name = QLineEdit("Cube")
        form = QFormLayout(panel)
        form.addRow("Object", self.obj_name)
        for i, axis in enumerate("XYZ"):
            form.addRow(f"Location {axis}", LinkedSlider(self, "location", i, -10, 10))
        form.addRow(
            "Rotation Z (deg)",
            LinkedSlider(self, "rotation_euler", 2, -180, 180, scale=1, to_blender=math.radians),
        )
        for i, axis in enumerate("XYZ"):
            s = LinkedSlider(self, "scale", i, 0.01, 5)
            s.slider.setValue(100)
            form.addRow(f"Scale {axis}", s)
        return panel

    def _reset_layout(self):
        self.restoreState(self._default_state)
        for d in self.docks.values():
            d.show()

    def closeEvent(self, event):
        settings = QSettings("BlenderLiveLink", "Scopes")
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("state", self.saveState())
        super().closeEvent(event)

    # ---------------- network ----------------
    def connect_to_blender(self):
        self.socket.abort()
        self.rx = bytearray()
        self.pending_header = None
        self.socket.connectToHost(HOST, PORT)

    def _state_changed(self, state):
        names = {
            QAbstractSocket.UnconnectedState: "disconnected",
            QAbstractSocket.HostLookupState: "looking up…",
            QAbstractSocket.ConnectingState: "connecting…",
            QAbstractSocket.ConnectedState: f"connected to {HOST}:{PORT}",
        }
        self.status.setText(names.get(state, str(state)))
        if state == QAbstractSocket.ConnectedState:
            self._send_config()  # tell Blender which image we want

    def _send_config(self):
        self._write({"type": "config", "histogram_source": self.source_box.currentData()})

    def _on_ready_read(self):
        self.rx += bytes(self.socket.readAll())
        latest = None  # only the newest frame/status is shown
        while True:
            if self.pending_header is not None:
                n = self.pending_header["bytes"]
                if len(self.rx) < n:
                    break
                latest = (self.pending_header, bytes(self.rx[:n]))
                del self.rx[:n]
                self.pending_header = None
                continue
            i = self.rx.find(b"\n")
            if i < 0:
                break
            line = bytes(self.rx[:i])
            del self.rx[: i + 1]
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "frame":
                self.pending_header = msg
            elif msg.get("type") == "status":
                latest = (msg, None)
        if latest is not None:
            self._handle(*latest)

    def _handle(self, msg, payload):
        if msg.get("source") != self.source_box.currentData():
            return  # stale message from before the source was switched
        warning = msg.get("warning", "")
        if payload is None:  # status: nothing to show
            self.frame_info.setText("")
            self.statusBar().showMessage(warning)
            self.hub.set_frame(None)
            return
        w, h = msg["width"], msg["height"]
        rgb = np.frombuffer(payload, dtype=np.uint8).reshape(h, w, 3)
        sw, sh = msg.get("source_width", w), msg.get("source_height", h)
        size = f"{sw}×{sh}" + (f" → {w}×{h}" if (sw, sh) != (w, h) else "")
        self.frame_info.setText(f"{size}  ({msg.get('method', '')})")
        self.statusBar().showMessage(warning)
        self.hub.set_frame(Frame(rgb, msg))

    def send(self, prop, index, value):
        self._write({"object": self.obj_name.text(), "prop": prop, "index": index, "value": value})

    def _write(self, msg):
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        self.socket.write((json.dumps(msg) + "\n").encode())
        self.socket.flush()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Window()
    w.show()
    sys.exit(app.exec())
