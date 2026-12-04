"""
Colour-grading scopes for the PySide <-> Blender live link.

All scopes are computed with numpy from one display-referred RGB8 image
(what you see in Blender) and drawn with QPainter:

    PreviewWidget      image preview: Normal / Clipping / False Color / Luma,
                       click to probe a pixel (right click clears the probe)
    HistogramWidget    Luma / RGB overlay / RGB parade, clipping percentages
    WaveformWidget     Luma / RGB overlay / RGB parade
    VectorscopeWidget  hue + saturation, 75 % / 100 % targets, skin tone line
    StatsWidget        min / max / mean / median / clipping per channel

ScopeHub holds the current frame and the probe and tells every widget
when either changes. Levels use Rec.709 luma and are shown in percent
(0 % = black, 100 % = white), like video scopes.
"""

import colorsys
import math

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QHeaderView,
    QAbstractItemView,
)

BACKGROUND = QColor(24, 24, 24)
GRID = QColor(255, 255, 255, 40)
GRID_TEXT = QColor(170, 170, 170)
PROBE = QColor(255, 220, 0)
CHANNEL_COLORS = {"r": (255, 70, 70), "g": (70, 230, 70), "b": (80, 130, 255), "l": (230, 230, 230)}
CHANNEL_NAMES = {"l": "Luma", "r": "Red", "g": "Green", "b": "Blue"}

# Rec.709 luma weights (integer version sums to 256 -> exact 0..255 range)
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
LUMA_INT = (54, 183, 19)

# Vectorscope: standard I-line ("skin tone line"), degrees from the +Cb axis
SKIN_TONE_ANGLE = 123.0


# =====================================================================
# computation (numpy only, no Qt)
# =====================================================================
class Frame:
    """One image from Blender, with the per-channel planes the scopes need."""

    def __init__(self, rgb, meta=None):
        self.rgb = np.ascontiguousarray(rgb, dtype=np.uint8)  # (h, w, 3), top row first
        self.meta = meta or {}
        self.height, self.width = self.rgb.shape[:2]
        r = self.rgb[..., 0].astype(np.uint16)
        g = self.rgb[..., 1].astype(np.uint16)
        b = self.rgb[..., 2].astype(np.uint16)
        luma = (LUMA_INT[0] * r + LUMA_INT[1] * g + LUMA_INT[2] * b) >> 8
        self.planes = {
            "r": self.rgb[..., 0],
            "g": self.rgb[..., 1],
            "b": self.rgb[..., 2],
            "l": luma.astype(np.uint8),
        }
        self._cache = {}

    def histogram(self, channel):
        key = ("hist", channel)
        if key not in self._cache:
            self._cache[key] = np.bincount(self.planes[channel].ravel(), minlength=256)
        return self._cache[key]

    def waveform(self, channel):
        """(256, width) counts: row = level (0 = black), column = image column."""
        key = ("wave", channel)
        if key not in self._cache:
            plane = self.planes[channel].astype(np.int64)
            cols = np.broadcast_to(np.arange(self.width), plane.shape)
            idx = plane * self.width + cols
            counts = np.bincount(idx.ravel(), minlength=256 * self.width)
            self._cache[key] = counts.reshape(256, self.width)
        return self._cache[key]

    def vectorscope(self, size, zoom):
        """(counts, mean_rgb) on a size x size grid; +Cb right, +Cr up."""
        key = ("vec", size, zoom)
        if key not in self._cache:
            rgb = self.rgb.reshape(-1, 3).astype(np.float32) / 255.0
            cb, cr = rgb_to_cbcr(rgb)
            x = ((cb * zoom + 0.5) * size).astype(np.int64)
            y = ((0.5 - cr * zoom) * size).astype(np.int64)
            ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            idx = y[ok] * size + x[ok]
            n = size * size
            counts = np.bincount(idx, minlength=n).astype(np.float32)
            sums = np.stack(
                [np.bincount(idx, weights=rgb[ok, c], minlength=n) for c in range(3)], axis=-1
            )
            mean = sums / np.maximum(counts, 1)[:, None]
            self._cache[key] = (counts.reshape(size, size), mean.reshape(size, size, 3))
        return self._cache[key]

    def stats(self, channel):
        key = ("stats", channel)
        if key not in self._cache:
            hist = self.histogram(channel)
            total = max(1, int(hist.sum()))
            levels = np.nonzero(hist)[0]
            cumulative = np.cumsum(hist)
            self._cache[key] = {
                "min": int(levels[0]) if len(levels) else 0,
                "max": int(levels[-1]) if len(levels) else 0,
                "mean": float((hist * np.arange(256)).sum() / total),
                "median": int(np.searchsorted(cumulative, total / 2.0)),
                "clip_low": 100.0 * hist[0] / total,
                "clip_high": 100.0 * hist[255] / total,
            }
        return self._cache[key]

    def probe(self, fx, fy, radius=1):
        """Mean RGB (0..255 floats) of a (2r+1)^2 block at fractional coords."""
        x = min(self.width - 1, max(0, int(fx * self.width)))
        y = min(self.height - 1, max(0, int(fy * self.height)))
        block = self.rgb[
            max(0, y - radius): y + radius + 1, max(0, x - radius): x + radius + 1
        ].reshape(-1, 3)
        return x, y, block.mean(axis=0)


def rgb_to_cbcr(rgb):
    """rgb: (..., 3) floats 0..1 -> (cb, cr), each -0.5..0.5 (Rec.709)."""
    y = rgb[..., 0] * LUMA_WEIGHTS[0] + rgb[..., 1] * LUMA_WEIGHTS[1] + rgb[..., 2] * LUMA_WEIGHTS[2]
    cb = (rgb[..., 2] - y) / (2.0 * (1.0 - LUMA_WEIGHTS[2]))
    cr = (rgb[..., 0] - y) / (2.0 * (1.0 - LUMA_WEIGHTS[0]))
    return cb, cr


def luma_of(rgb255):
    return sum(w * c for w, c in zip(LUMA_WEIGHTS, rgb255))


def density_to_intensity(counts, reference, gain):
    """Map hit counts to 0..1 brightness (sqrt curve, like a phosphor scope)."""
    v = counts.astype(np.float32) * (gain / max(1.0, reference))
    return np.sqrt(np.clip(v, 0.0, 1.0))


def _glow(img):
    """Spread each point a little so single-colour areas stay visible."""
    out = img.copy()
    for (dy, dx), k in (((0, 1), 0.7), ((0, -1), 0.7), ((1, 0), 0.7), ((-1, 0), 0.7),
                        ((1, 1), 0.45), ((1, -1), 0.45), ((-1, 1), 0.45), ((-1, -1), 0.45)):
        out = np.maximum(out, np.roll(np.roll(img, dy, 0), dx, 1) * k)
    return out


def to_qimage(rgb_float):
    """(h, w, 3) floats 0..1 -> QImage (deep copy)."""
    arr = np.ascontiguousarray((np.clip(rgb_float, 0, 1) * 255).astype(np.uint8))
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# False colour bands in luma % (close to the common ARRI-style scheme)
FALSE_COLOR_BANDS = (
    (0.0, 2.5, (128, 0, 160), "black clip"),
    (2.5, 4.0, (0, 70, 255), "near black"),
    (38.0, 42.0, (0, 190, 0), "18% grey"),
    (52.0, 56.0, (255, 130, 170), "skin +1"),
    (97.0, 99.0, (255, 230, 0), "near white"),
    (99.0, 100.01, (230, 0, 0), "white clip"),
)


# =====================================================================
# shared state
# =====================================================================
class ScopeHub(QObject):
    frameChanged = Signal()
    probeChanged = Signal()

    def __init__(self):
        super().__init__()
        self.frame = None
        self.probe_pos = None  # (fx, fy) in 0..1, top-left origin

    def set_frame(self, frame):
        self.frame = frame
        self.frameChanged.emit()

    def set_probe(self, pos):
        self.probe_pos = pos
        self.probeChanged.emit()

    def probe_value(self):
        if self.frame is None or self.probe_pos is None:
            return None
        return self.frame.probe(*self.probe_pos)


# =====================================================================
# widgets
# =====================================================================
def _toolbar(*widgets):
    bar = QHBoxLayout()
    bar.setContentsMargins(4, 2, 4, 2)
    for w in widgets:
        if w == "stretch":
            bar.addStretch(1)
        else:
            bar.addWidget(w)
    return bar


def _gain_slider(default=50):
    s = QSlider(Qt.Horizontal)
    s.setRange(1, 100)
    s.setValue(default)
    s.setMaximumWidth(110)
    s.setToolTip("Brightness")
    return s


def _gain_value(slider):
    # 1..100 -> roughly 0.1x .. 10x, 50 -> 1x
    return 10.0 ** ((slider.value() - 50) / 50.0)


class _Canvas(QWidget):
    """A plain widget that forwards painting to a callback."""

    def __init__(self, paint, min_h=150):
        super().__init__()
        self._paint = paint
        self.setMinimumSize(160, min_h)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), BACKGROUND)
        self._paint(p, self.rect())


def _draw_waiting(p, rect):
    p.setPen(GRID_TEXT)
    p.drawText(rect, Qt.AlignCenter, "waiting for Blender…")


def _draw_level_grid(p, plot, label_side="left"):
    """Horizontal lines at 0/25/50/75/100 % (and faint 10 % steps)."""
    small = QFont()
    small.setPointSizeF(7.5)
    p.setFont(small)
    for pct in range(0, 101, 10):
        y = plot.bottom() - pct / 100.0 * plot.height()
        major = pct % 25 == 0
        p.setPen(QPen(GRID if major else QColor(255, 255, 255, 18), 1))
        p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        if major:
            p.setPen(GRID_TEXT)
            if label_side == "left":
                p.drawText(QRectF(0, y - 7, plot.left() - 3, 14), Qt.AlignRight | Qt.AlignVCenter, str(pct))


# ---------------------------------------------------------------------
class PreviewWidget(QWidget):
    MODES = ("Normal", "Clipping", "False Color", "Luma")

    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.mode = QComboBox()
        self.mode.addItems(self.MODES)
        self.low = QDoubleSpinBox(decimals=1, minimum=0, maximum=50, value=1.0, suffix=" %")
        self.high = QDoubleSpinBox(decimals=1, minimum=50, maximum=100, value=99.0, suffix=" %")
        self.low.setToolTip("Clipping view: pixels with luma at or below this are blue")
        self.high.setToolTip("Clipping view: pixels with any channel at or above this are red")
        self.info = QLabel("Click the image to probe a pixel (right click clears).")
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.legend = QLabel("")
        self.legend.setTextFormat(Qt.RichText)
        self.canvas = _Canvas(self._paint, 200)
        self.canvas.mousePressEvent = self._mouse
        self.canvas.mouseMoveEvent = self._mouse

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(_toolbar(QLabel("View"), self.mode, QLabel("Shadows ≤"), self.low,
                               QLabel("Highlights ≥"), self.high, "stretch"))
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.legend)
        lay.addWidget(self.info)

        for w in (self.mode,):
            w.currentIndexChanged.connect(self._settings_changed)
        for w in (self.low, self.high):
            w.valueChanged.connect(self._settings_changed)
        hub.frameChanged.connect(self._frame_changed)
        hub.probeChanged.connect(self._probe_changed)
        self._image = None
        self._settings_changed()

    # --- interaction
    def _image_rect(self):
        f = self.hub.frame
        if f is None:
            return None
        r = self.canvas.rect().adjusted(4, 4, -4, -4)
        scale = min(r.width() / f.width, r.height() / f.height)
        w, h = f.width * scale, f.height * scale
        return QRectF(r.x() + (r.width() - w) / 2, r.y() + (r.height() - h) / 2, w, h)

    def _mouse(self, event):
        if event.buttons() & Qt.RightButton:
            self.hub.set_probe(None)
            return
        if not event.buttons() & Qt.LeftButton:
            return
        r = self._image_rect()
        if r is None:
            return
        pos = event.position()
        fx = (pos.x() - r.x()) / r.width()
        fy = (pos.y() - r.y()) / r.height()
        if 0 <= fx < 1 and 0 <= fy < 1:
            self.hub.set_probe((fx, fy))

    # --- updates
    def _settings_changed(self, *_):
        mode = self.mode.currentText()
        self.low.setEnabled(mode == "Clipping")
        self.high.setEnabled(mode == "Clipping")
        if mode == "False Color":
            items = "  ".join(
                f'<span style="background:rgb{c};color:{"#000" if sum(c) > 380 else "#fff"}">'
                f"&nbsp;{a:g}–{min(b, 100):g}% {name}&nbsp;</span>"
                for a, b, c, name in FALSE_COLOR_BANDS
            )
            self.legend.setText(items)
            self.legend.show()
        elif mode == "Clipping":
            self.legend.setText(
                '<span style="color:#ff4040">■</span> any channel ≥ highlights &nbsp; '
                '<span style="color:#4080ff">■</span> luma ≤ shadows'
            )
            self.legend.show()
        else:
            self.legend.hide()
        self._rebuild()

    def _frame_changed(self):
        self._rebuild()
        self._probe_changed()

    def _rebuild(self):
        f = self.hub.frame
        if f is None:
            self._image = None
            self.canvas.update()
            return
        mode = self.mode.currentText()
        luma = f.planes["l"]
        if mode == "Normal":
            img = f.rgb
        elif mode == "Luma":
            img = np.repeat(luma[..., None], 3, axis=2)
        elif mode == "Clipping":
            img = f.rgb.copy()
            hi = self.high.value() / 100.0 * 255.0
            lo = self.low.value() / 100.0 * 255.0
            img[luma <= lo] = (40, 110, 255)
            img[f.rgb.max(axis=2) >= hi] = (255, 40, 40)
        else:  # False colour: grey image with coloured exposure bands
            img = np.repeat(luma[..., None], 3, axis=2)
            pct = luma.astype(np.float32) / 255.0 * 100.0
            for a, b, color, _name in FALSE_COLOR_BANDS:
                img[(pct >= a) & (pct < b)] = color
        img = np.ascontiguousarray(img, dtype=np.uint8)
        self._image = QImage(img.data, f.width, f.height, 3 * f.width, QImage.Format_RGB888).copy()
        self.canvas.update()

    def _probe_changed(self):
        value = self.hub.probe_value()
        if value is None:
            self.info.setText("Click the image to probe a pixel (right click clears).")
        else:
            x, y, rgb = value
            r, g, b = rgb
            h, _l, _s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
            _h, s, _v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
            self.info.setText(
                f"x {x}  y {y}  (3×3 avg)   "
                f"RGB {r:.0f} {g:.0f} {b:.0f}  |  {r / 255:.3f} {g / 255:.3f} {b / 255:.3f}   "
                f"Luma {luma_of(rgb) / 2.55:.1f}%   Hue {h * 360:.0f}°  Sat {s * 100:.0f}%   "
                f"#{int(round(r)):02X}{int(round(g)):02X}{int(round(b)):02X}"
            )
        self.canvas.update()

    def _paint(self, p, rect):
        if self._image is None:
            _draw_waiting(p, rect)
            return
        r = self._image_rect()
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(r, self._image)
        if self.hub.probe_pos is not None:
            fx, fy = self.hub.probe_pos
            x, y = r.x() + fx * r.width(), r.y() + fy * r.height()
            p.setPen(QPen(QColor(0, 0, 0), 3))
            p.drawEllipse(QPointF(x, y), 6, 6)
            p.setPen(QPen(PROBE, 1.5))
            p.drawEllipse(QPointF(x, y), 6, 6)
            p.drawLine(QPointF(x - 12, y), QPointF(x - 7, y))
            p.drawLine(QPointF(x + 7, y), QPointF(x + 12, y))
            p.drawLine(QPointF(x, y - 12), QPointF(x, y - 7))
            p.drawLine(QPointF(x, y + 7), QPointF(x, y + 12))


# ---------------------------------------------------------------------
class HistogramWidget(QWidget):
    MODES = ("RGB", "Luma", "Parade")

    def __init__(self, hub, mode="RGB"):
        super().__init__()
        self.hub = hub
        self.mode = QComboBox()
        self.mode.addItems(self.MODES)
        self.mode.setCurrentText(mode)
        self.log = QCheckBox("Log")
        self.log.setChecked(True)
        self.canvas = _Canvas(self._paint)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(_toolbar(self.mode, self.log, "stretch"))
        lay.addWidget(self.canvas, 1)
        self.mode.currentIndexChanged.connect(self.canvas.update)
        self.log.toggled.connect(self.canvas.update)
        hub.frameChanged.connect(self.canvas.update)
        hub.probeChanged.connect(self.canvas.update)

    def _paint(self, p, rect):
        f = self.hub.frame
        if f is None:
            _draw_waiting(p, rect)
            return
        mode = self.mode.currentText()
        if mode == "Luma":
            sections = [("l",)]
        elif mode == "RGB":
            sections = [("l", "r", "g", "b")]
        else:
            sections = [("r",), ("g",), ("b",)]

        f_scale = np.log1p if self.log.isChecked() else (lambda a: a.astype(np.float64))
        gap = 8
        plot_all = QRectF(rect).adjusted(6, 16, -6, -6)
        sw = (plot_all.width() - gap * (len(sections) - 1)) / len(sections)
        probe = self.hub.probe_value()

        for si, channels in enumerate(sections):
            plot = QRectF(plot_all.x() + si * (sw + gap), plot_all.y(), sw, plot_all.height())
            # vertical grid at 0/25/50/75/100 %
            p.setPen(QPen(GRID, 1))
            for pct in (0, 25, 50, 75, 100):
                x = plot.left() + pct / 100.0 * plot.width()
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            values = {c: f_scale(f.histogram(c)) for c in channels}
            peak = max(float(v.max()) for v in values.values()) or 1.0
            p.save()
            p.setRenderHint(QPainter.Antialiasing)
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            for c in channels:
                r, g, b = CHANNEL_COLORS[c]
                alpha = 70 if (c == "l" and len(channels) > 1) else 170
                path = QPainterPath()
                path.moveTo(plot.left(), plot.bottom())
                v = values[c]
                for i in range(256):
                    path.lineTo(plot.left() + i / 255.0 * plot.width(),
                                plot.bottom() - v[i] / peak * plot.height())
                path.lineTo(plot.right(), plot.bottom())
                path.closeSubpath()
                p.fillPath(path, QColor(r, g, b, alpha))
            p.restore()
            # probe marker
            if probe is not None:
                _x, _y, rgb = probe
                for c in channels:
                    level = luma_of(rgb) if c == "l" else rgb["rgb".index(c)]
                    x = plot.left() + level / 255.0 * plot.width()
                    p.setPen(QPen(PROBE if len(channels) > 1 or c == "l" else QColor(*CHANNEL_COLORS[c]), 1, Qt.DashLine))
                    p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            # clipping percentages (luma, or the channel of this parade section)
            small = QFont()
            small.setPointSizeF(7.5)
            p.setFont(small)
            clip_channels = channels if len(channels) == 1 else ("r", "g", "b")
            low = max(f.stats(c)["clip_low"] for c in clip_channels)
            high = max(f.stats(c)["clip_high"] for c in clip_channels)
            p.setPen(QColor(120, 160, 255) if low >= 0.1 else GRID_TEXT)
            p.drawText(QRectF(plot.left(), rect.top() + 1, plot.width() / 2, 14),
                       Qt.AlignLeft | Qt.AlignVCenter, f"◀ {low:.1f}%")
            p.setPen(QColor(255, 90, 90) if high >= 0.1 else GRID_TEXT)
            p.drawText(QRectF(plot.center().x(), rect.top() + 1, plot.width() / 2, 14),
                       Qt.AlignRight | Qt.AlignVCenter, f"{high:.1f}% ▶")


# ---------------------------------------------------------------------
class WaveformWidget(QWidget):
    MODES = ("Luma", "RGB", "Parade")

    def __init__(self, hub, mode="Luma"):
        super().__init__()
        self.hub = hub
        self.mode = QComboBox()
        self.mode.addItems(self.MODES)
        self.mode.setCurrentText(mode)
        self.gain = _gain_slider()
        self.canvas = _Canvas(self._paint)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(_toolbar(self.mode, QLabel("Brightness"), self.gain, "stretch"))
        lay.addWidget(self.canvas, 1)
        self._image = None
        self.mode.currentIndexChanged.connect(self._rebuild)
        self.gain.valueChanged.connect(self._rebuild)
        hub.frameChanged.connect(self._rebuild)
        hub.probeChanged.connect(self.canvas.update)

    def _rebuild(self, *_):
        f = self.hub.frame
        if f is None:
            self._image = None
            self.canvas.update()
            return
        gain = _gain_value(self.gain) * 25.0
        ref = f.height / 256.0  # average hits per level in one column
        mode = self.mode.currentText()
        if mode == "Luma":
            v = density_to_intensity(f.waveform("l"), ref, gain)[::-1]
            img = np.stack([v * 0.85, v, v * 0.85], axis=-1)
        elif mode == "RGB":
            img = np.stack(
                [density_to_intensity(f.waveform(c), ref, gain)[::-1] for c in "rgb"], axis=-1
            )
        else:
            parts = []
            for c in "rgb":
                v = density_to_intensity(f.waveform(c), ref, gain)[::-1]
                col = np.array(CHANNEL_COLORS[c], np.float32) / 255.0
                parts.append(v[..., None] * col)
                parts.append(np.zeros((256, max(2, f.width // 40), 3), np.float32))
            img = np.concatenate(parts[:-1], axis=1)
        self._image = to_qimage(img)
        self.canvas.update()

    def _paint(self, p, rect):
        if self._image is None:
            _draw_waiting(p, rect)
            return
        plot = QRectF(rect).adjusted(30, 8, -6, -8)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(plot, self._image)
        _draw_level_grid(p, plot)

        probe = self.hub.probe_value()
        if probe is not None:
            _x, _y, rgb = probe
            fx = self.hub.probe_pos[0]
            mode = self.mode.currentText()
            f = self.hub.frame
            if mode == "Parade":
                gap = max(2, f.width // 40)
                total = 3 * f.width + 2 * gap
                spans = [((i * (f.width + gap)) / total, f.width / total) for i in range(3)]
                targets = [(spans[i], rgb[i], QColor(*CHANNEL_COLORS[c])) for i, c in enumerate("rgb")]
            elif mode == "RGB":
                targets = [((0, 1), rgb[i], QColor(*CHANNEL_COLORS[c])) for i, c in enumerate("rgb")]
            else:
                targets = [((0, 1), luma_of(rgb), PROBE)]
            for (start, width), level, color in targets:
                x = plot.left() + (start + fx * width) * plot.width()
                y = plot.bottom() - level / 255.0 * plot.height()
                p.setPen(QPen(QColor(255, 220, 0, 90), 1, Qt.DashLine))
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
                p.setPen(QPen(QColor(0, 0, 0), 3))
                p.drawEllipse(QPointF(x, y), 4, 4)
                p.setPen(QPen(color, 1.5))
                p.drawEllipse(QPointF(x, y), 4, 4)


# ---------------------------------------------------------------------
class VectorscopeWidget(QWidget):
    SIZE = 256
    TARGETS = (
        ("R", (1, 0, 0)), ("Yl", (1, 1, 0)), ("G", (0, 1, 0)),
        ("Cy", (0, 1, 1)), ("B", (0, 0, 1)), ("Mg", (1, 0, 1)),
    )

    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.zoom = QComboBox()
        self.zoom.addItems(["1×", "2×", "4×"])
        self.color = QCheckBox("Color")
        self.color.setChecked(True)
        self.skin = QCheckBox("Skin line")
        self.skin.setChecked(True)
        self.gain = _gain_slider()
        self.canvas = _Canvas(self._paint, 200)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(_toolbar(QLabel("Zoom"), self.zoom, self.color, self.skin,
                               QLabel("Brightness"), self.gain, "stretch"))
        lay.addWidget(self.canvas, 1)
        self._image = None
        for w in (self.zoom,):
            w.currentIndexChanged.connect(self._rebuild)
        self.color.toggled.connect(self._rebuild)
        self.skin.toggled.connect(self.canvas.update)
        self.gain.valueChanged.connect(self._rebuild)
        hub.frameChanged.connect(self._rebuild)
        hub.probeChanged.connect(self.canvas.update)

    def _zoom(self):
        return (1, 2, 4)[self.zoom.currentIndex()]

    def _rebuild(self, *_):
        f = self.hub.frame
        if f is None:
            self._image = None
            self.canvas.update()
            return
        counts, mean = f.vectorscope(self.SIZE, self._zoom())
        ref = f.width * f.height / (self.SIZE * self.SIZE)
        v = density_to_intensity(counts, ref, _gain_value(self.gain) * 2.0)
        if self.color.isChecked():
            peak = np.maximum(mean.max(axis=-1, keepdims=True), 1e-3)
            hue = mean / peak  # full-brightness version of each bin's colour
            img = hue * (0.25 + 0.75 * v[..., None]) * (v[..., None] > 0)
        else:
            img = np.repeat(v[..., None], 3, axis=2)
        self._image = to_qimage(_glow(img))
        self.canvas.update()

    def _paint(self, p, rect):
        side = min(rect.width(), rect.height()) - 12
        sq = QRectF(rect.center().x() - side / 2, rect.center().y() - side / 2, side, side)
        c = sq.center()
        radius = side / 2
        zoom = self._zoom()

        def to_point(cb, cr):
            return QPointF(c.x() + cb * zoom * 2 * radius, c.y() - cr * zoom * 2 * radius)

        # graticule
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(GRID, 1))
        p.drawEllipse(c, radius, radius)
        for k in range(12):  # 30° ticks
            a = math.radians(k * 30)
            p.drawLine(QPointF(c.x() + 0.94 * radius * math.cos(a), c.y() - 0.94 * radius * math.sin(a)),
                       QPointF(c.x() + radius * math.cos(a), c.y() - radius * math.sin(a)))
        p.drawLine(QPointF(c.x() - radius, c.y()), QPointF(c.x() + radius, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - radius), QPointF(c.x(), c.y() + radius))

        if self._image is not None:
            p.save()
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(sq, self._image)
            p.restore()
        else:
            _draw_waiting(p, rect)

        # 75 % (box) and 100 % (label) colour targets
        small = QFont()
        small.setPointSizeF(7.5)
        p.setFont(small)
        for name, rgb in self.TARGETS:
            col = QColor(*(int(v * 200 + 55) for v in rgb))
            for amount, box in ((0.75, True), (1.0, False)):
                cb, cr = rgb_to_cbcr(np.array(rgb, np.float32) * amount)
                pt = to_point(float(cb), float(cr))
                if box:
                    p.setPen(QPen(col, 1))
                    p.drawRect(QRectF(pt.x() - 5, pt.y() - 5, 10, 10))
                elif sq.adjusted(-2, -2, 2, 2).contains(pt):
                    p.setPen(col)
                    p.drawText(QRectF(pt.x() - 12, pt.y() - 8, 24, 16), Qt.AlignCenter, name)

        if self.skin.isChecked():
            a = math.radians(SKIN_TONE_ANGLE)
            p.setPen(QPen(QColor(255, 190, 150, 170), 1, Qt.DashLine))
            p.drawLine(c, QPointF(c.x() + radius * math.cos(a), c.y() - radius * math.sin(a)))

        probe = self.hub.probe_value()
        if probe is not None:
            _x, _y, rgb = probe
            cb, cr = rgb_to_cbcr(np.array(rgb, np.float32) / 255.0)
            pt = to_point(float(cb), float(cr))
            p.setPen(QPen(QColor(0, 0, 0), 3))
            p.drawEllipse(pt, 5, 5)
            p.setPen(QPen(PROBE, 1.5))
            p.drawEllipse(pt, 5, 5)


# ---------------------------------------------------------------------
class StatsWidget(QWidget):
    COLUMNS = ("Min", "Max", "Mean", "Median", "Black clip", "White clip")

    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.table = QTableWidget(4, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setVerticalHeaderLabels([CHANNEL_NAMES[c] for c in "lrgb"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(130)
        note = QLabel("Levels in % (0 = black, 100 = white). Clip = pixels at exactly 0 or 255.")
        note.setStyleSheet("color: gray;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table, 1)
        lay.addWidget(note)
        hub.frameChanged.connect(self._update)

    def _update(self):
        f = self.hub.frame
        if f is None:
            self.table.clearContents()
            return
        for row, c in enumerate("lrgb"):
            s = f.stats(c)
            values = (
                f"{s['min'] / 2.55:.1f}", f"{s['max'] / 2.55:.1f}", f"{s['mean'] / 2.55:.1f}",
                f"{s['median'] / 2.55:.1f}", f"{s['clip_low']:.2f}%", f"{s['clip_high']:.2f}%",
            )
            for col, text in enumerate(values):
                item = self.table.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    item.setTextAlignment(Qt.AlignCenter)
                    self.table.setItem(row, col, item)
                item.setText(text)
                warn = (col == 4 and s["clip_low"] >= 0.1) or (col == 5 and s["clip_high"] >= 0.1)
                item.setForeground(QColor(255, 90, 90) if warn else self.palette().text().color())
