"""LUT file parsers.

Every parser returns a :class:`LUT`. The rest of the add-on only deals with
that one structure, so adding a new file format means adding one parser.

This module does not import bpy, so it can be tested outside Blender.
"""

import os
from dataclasses import dataclass, field

import numpy as np


class LUTParseError(Exception):
    pass


@dataclass
class LUT:
    """A colour transform made of an optional 1D LUT followed by an optional 3D LUT.

    lut1d:  (M, 3) float32. Output for each channel, M evenly spaced input samples.
    lut3d:  (N, N, N, 3) float32, indexed [b, g, r] (red varies fastest, as in .cube).
    *_min / *_max: input range of each stage, per channel (3,). Inputs are mapped
    from [min, max] to [0, 1] and clamped before the stage is applied.
    """

    title: str = ""
    lut1d: np.ndarray = None
    lut1d_min: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    lut1d_max: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))
    lut3d: np.ndarray = None
    lut3d_min: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    lut3d_max: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))

    def validate(self):
        if self.lut1d is None and self.lut3d is None:
            raise LUTParseError("The file contains no LUT data.")
        if self.lut1d is not None and (self.lut1d.ndim != 2 or self.lut1d.shape[1] != 3
                                       or self.lut1d.shape[0] < 2):
            raise LUTParseError("Invalid 1D LUT shape %s." % (self.lut1d.shape,))
        if self.lut3d is not None:
            n = self.lut3d.shape[0]
            if self.lut3d.shape != (n, n, n, 3) or n < 2:
                raise LUTParseError("Invalid 3D LUT shape %s." % (self.lut3d.shape,))
        for lo, hi in ((self.lut1d_min, self.lut1d_max), (self.lut3d_min, self.lut3d_max)):
            if np.any(hi <= lo):
                raise LUTParseError("Input range maximum must be greater than minimum.")
        return self


# --------------------------------------------------------------------------- .cube


def _floats(tokens, count, line_no, what):
    if len(tokens) != count:
        raise LUTParseError("Line %d: %s expects %d values." % (line_no, what, count))
    try:
        return [float(t) for t in tokens]
    except ValueError:
        raise LUTParseError("Line %d: invalid number in %s." % (line_no, what))


def parse_cube(path):
    """Adobe / Iridas / DaVinci Resolve .cube.

    Supports LUT_1D_SIZE, LUT_3D_SIZE (alone or both: the 1D LUT is then a shaper
    applied before the 3D LUT, as Resolve writes them), DOMAIN_MIN / DOMAIN_MAX,
    LUT_1D_INPUT_RANGE and LUT_3D_INPUT_RANGE.
    """
    title = ""
    size1d = size3d = None
    domain_min = domain_max = None
    range1d = range3d = None
    rows = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tokens = line.split()
            key = tokens[0].upper()
            if key == "TITLE":
                title = line[5:].strip().strip('"')
            elif key == "LUT_1D_SIZE":
                size1d = int(_floats(tokens[1:], 1, line_no, key)[0])
            elif key == "LUT_3D_SIZE":
                size3d = int(_floats(tokens[1:], 1, line_no, key)[0])
            elif key == "DOMAIN_MIN":
                domain_min = _floats(tokens[1:], 3, line_no, key)
            elif key == "DOMAIN_MAX":
                domain_max = _floats(tokens[1:], 3, line_no, key)
            elif key == "LUT_1D_INPUT_RANGE":
                range1d = _floats(tokens[1:], 2, line_no, key)
            elif key == "LUT_3D_INPUT_RANGE":
                range3d = _floats(tokens[1:], 2, line_no, key)
            elif key[0].isdigit() or key[0] in "+-.":
                rows.append(_floats(tokens, 3, line_no, "a data row"))
            # Unknown keywords are ignored, as other applications do.

    if size1d is None and size3d is None:
        raise LUTParseError("No LUT_1D_SIZE or LUT_3D_SIZE found.")
    expected = (size1d or 0) + (size3d or 0) ** 3
    if len(rows) != expected:
        raise LUTParseError("Expected %d data rows, found %d." % (expected, len(rows)))

    data = np.asarray(rows, dtype=np.float32)
    lut = LUT(title=title or os.path.splitext(os.path.basename(path))[0])

    if size1d:
        lut.lut1d = data[:size1d]
        data = data[size1d:]
        if range1d:
            lut.lut1d_min[:] = range1d[0]
            lut.lut1d_max[:] = range1d[1]
    if size3d:
        lut.lut3d = data.reshape(size3d, size3d, size3d, 3)
        if range3d:
            lut.lut3d_min[:] = range3d[0]
            lut.lut3d_max[:] = range3d[1]
        elif domain_min or domain_max:
            lut.lut3d_min[:] = domain_min or (0, 0, 0)
            lut.lut3d_max[:] = domain_max or (1, 1, 1)
    elif (domain_min or domain_max) and not range1d:
        lut.lut1d_min[:] = domain_min or (0, 0, 0)
        lut.lut1d_max[:] = domain_max or (1, 1, 1)

    return lut.validate()


# --------------------------------------------------------------------------- Hald CLUT


def hald_from_pixels(pixels):
    """Build a LUT from a Hald CLUT image.

    pixels: (H, W, >=3) float array in reading order (row 0 is the top row),
    values already decoded to 0-1 without any colour conversion.
    """
    h, w = pixels.shape[:2]
    level = round(w ** (1.0 / 3.0))
    if h != w or level ** 3 != w or level < 2:
        raise LUTParseError(
            "A Hald CLUT must be a square image whose side is a cube number "
            "(for example 512x512 for level 8); this one is %dx%d." % (w, h))
    n = level * level
    # Pixel i in reading order holds entry r = i % n, g = (i // n) % n, b = i // n²,
    # which is exactly a row-major reshape to [b, g, r].
    return LUT(lut3d=np.ascontiguousarray(pixels[..., :3], dtype=np.float32).reshape(n, n, n, 3))


# --------------------------------------------------------------------------- registry

# Text formats parsed here. Image formats (Hald) are read through Blender's
# image loader in __init__.py and then passed to hald_from_pixels().
TEXT_PARSERS = {
    ".cube": parse_cube,
}

HALD_EXTENSIONS = {".png", ".tif", ".tiff", ".exr", ".bmp", ".tga", ".jpg", ".jpeg"}


def parse_text_file(path):
    ext = os.path.splitext(path)[1].lower()
    parser = TEXT_PARSERS.get(ext)
    if parser is None:
        raise LUTParseError("Unsupported LUT format: %s" % ext)
    return parser(path)
