"""
PySide side of the PySide <-> Blender live link.

Run with a normal Python that has PySide6 installed:
    pip install PySide6
    python pyside_client.py

First run blender_server.py inside Blender. Moving a slider sends the
value to Blender immediately and the object updates in the viewport.
"""

import json
import math
import sys

from PySide6.QtCore import Qt
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtWidgets import (
    QApplication,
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


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Blender Live Link")

        self.socket = QTcpSocket(self)
        self.socket.stateChanged.connect(self._state_changed)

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

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(form)

        self.connect_to_blender()

    def connect_to_blender(self):
        self.socket.abort()
        self.socket.connectToHost(HOST, PORT)

    def _state_changed(self, state):
        names = {
            QAbstractSocket.UnconnectedState: "disconnected",
            QAbstractSocket.HostLookupState: "looking up…",
            QAbstractSocket.ConnectingState: "connecting…",
            QAbstractSocket.ConnectedState: f"connected to {HOST}:{PORT}",
        }
        self.status.setText(names.get(state, str(state)))

    def send(self, prop, index, value):
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        msg = {"object": self.obj_name.text(), "prop": prop, "index": index, "value": value}
        self.socket.write((json.dumps(msg) + "\n").encode())
        self.socket.flush()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Window()
    w.resize(420, 320)
    w.show()
    sys.exit(app.exec())
