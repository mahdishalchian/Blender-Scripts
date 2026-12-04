"""
PySide side of the PySide <-> Blender live link.

Run with a normal Python that has PySide6 installed:
    pip install PySide6
    python pyside_client.py

First run blender_server.py inside Blender. Moving a slider sends the
value to Blender immediately and the object updates in the viewport.
Blender sends back a live RGB/luminance histogram, drawn at the bottom
of the window. Sources:
  "Camera"       - live, only the scene camera's frame, no overlays/gizmos
  "Viewport"     - live, the whole 3D viewport as you see it
  "Render (F12)" - the final render output; follows re-renders and
                   Color Management changes
"""

import json
import math
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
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


class HistogramWidget(QWidget):
    """Draws R, G, B and luminance histograms (256 bins each)."""

    CHANNELS = (
        ("l", QColor(220, 220, 220, 70)),
        ("r", QColor(255, 60, 60, 150)),
        ("g", QColor(60, 230, 60, 150)),
        ("b", QColor(70, 120, 255, 150)),
    )

    def __init__(self):
        super().__init__()
        self.data = None
        self.log_scale = True
        self.setMinimumHeight(180)

    def set_data(self, data):
        self.data = data
        self.update()

    def set_log_scale(self, enabled):
        self.log_scale = bool(enabled)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(28, 28, 28))
        w, h = self.width(), self.height()

        if not self.data:
            p.setPen(QColor(140, 140, 140))
            p.drawText(self.rect(), Qt.AlignCenter, "waiting for Blender…")
            return

        f = math.log1p if self.log_scale else float
        values = {k: [f(v) for v in self.data[k]] for k, _ in self.CHANNELS}
        peak = max(max(v) for v in values.values()) or 1.0

        p.setRenderHint(QPainter.Antialiasing)
        p.setCompositionMode(QPainter.CompositionMode_Plus)  # additive like Photoshop
        for key, color in self.CHANNELS:
            path = QPainterPath()
            path.moveTo(0, h)
            for i, v in enumerate(values[key]):
                path.lineTo(i * (w - 1) / 255.0, h - v / peak * (h - 4))
            path.lineTo(w - 1, h)
            path.closeSubpath()
            p.fillPath(path, color)


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Blender Live Link")

        self.socket = QTcpSocket(self)
        self.socket.stateChanged.connect(self._state_changed)
        self.socket.readyRead.connect(self._on_ready_read)
        self.rx = b""

        self.obj_name = QLineEdit("Cube")
        self.status = QLabel("disconnected")
        connect_btn = QPushButton("Connect")
        connect_btn.clicked.connect(self.connect_to_blender)

        form = QFormLayout()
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

        top = QHBoxLayout()
        top.addWidget(connect_btn)
        top.addWidget(self.status, 1)

        self.histogram = HistogramWidget()
        self.hist_info = QLabel("")
        self.hist_warning = QLabel("")
        self.hist_warning.setStyleSheet("color: #e0a030;")
        self.hist_warning.setWordWrap(True)
        self.source_box = QComboBox()
        self.source_box.addItem("Camera", "camera")
        self.source_box.addItem("Viewport", "viewport")
        self.source_box.addItem("Render (F12)", "render")
        self.source_box.currentIndexChanged.connect(self._send_config)
        log_box = QCheckBox("Log scale")
        log_box.setChecked(True)
        log_box.toggled.connect(self.histogram.set_log_scale)
        hist_bar = QHBoxLayout()
        hist_bar.addWidget(QLabel("Histogram"))
        hist_bar.addWidget(self.source_box)
        hist_bar.addWidget(self.hist_info, 1)
        hist_bar.addWidget(log_box)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(form)
        lay.addLayout(hist_bar)
        lay.addWidget(self.hist_warning)
        lay.addWidget(self.histogram, 1)

        self.connect_to_blender()

    def connect_to_blender(self):
        self.socket.abort()
        self.rx = b""
        self.socket.connectToHost(HOST, PORT)

    def _send_config(self):
        self._write({"type": "config", "histogram_source": self.source_box.currentData()})

    def _state_changed(self, state):
        names = {
            QAbstractSocket.UnconnectedState: "disconnected",
            QAbstractSocket.HostLookupState: "looking up…",
            QAbstractSocket.ConnectingState: "connecting…",
            QAbstractSocket.ConnectedState: f"connected to {HOST}:{PORT}",
        }
        self.status.setText(names.get(state, str(state)))
        if state == QAbstractSocket.ConnectedState:
            self._send_config()  # tell Blender which histogram we want

    def _on_ready_read(self):
        self.rx += bytes(self.socket.readAll())
        *lines, self.rx = self.rx.split(b"\n")
        latest = None
        for line in lines:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") in ("histogram", "status"):
                latest = msg  # only handle the newest one
        if latest is None:
            return
        if latest.get("source") != self.source_box.currentData():
            return  # stale message from before the source was switched
        self.hist_warning.setText(latest.get("warning", ""))
        if latest["type"] == "histogram":
            self.hist_info.setText(f"{latest['width']}×{latest['height']}  ({latest['method']})")
            self.histogram.set_data(latest)
        else:
            self.hist_info.setText("")
            self.histogram.set_data(None)

    def send(self, prop, index, value):
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        self._write({"object": self.obj_name.text(), "prop": prop, "index": index, "value": value})

    def _write(self, msg):
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        self.socket.write((json.dumps(msg) + "\n").encode())
        self.socket.flush()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Window()
    w.resize(480, 560)
    w.show()
    sys.exit(app.exec())
