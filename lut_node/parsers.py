"""LUT file parsers.

Every parser returns a list of :class:`LUT` objects (usually one; a CDL
collection can hold several). A LUT is a chain of stages applied in order:

    Stage1D      per-channel curve, M samples (linear input range, or a
                 half-float domain where the sample index is the half bit pattern)
    Stage3D      N×N×N cube, trilinear interpolation
    StageMatrix  3×4 matrix: out = M[:, :3] @ rgb + M[:, 3]
    StageCDL     ASC CDL: slope, offset, power, saturation

The rest of the add-on only deals with these stages, so adding a file format
means adding one parser. The formats follow OpenColorIO's readers, which the
tests compare against.

This module does not import bpy, so it can be tested outside Blender.
"""

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np


class LUTParseError(Exception):
    pass


def _ones():
    return np.ones(3, np.float32)


def _zeros():
    return np.zeros(3, np.float32)


@dataclass
class Stage1D:
    table: np.ndarray                      # (M, 3)
    lo: np.ndarray = field(default_factory=_zeros)
    hi: np.ndarray = field(default_factory=_ones)
    half_domain: bool = False              # index = half-float bits of the input (M == 65536)


@dataclass
class Stage3D:
    table: np.ndarray                      # (N, N, N, 3) indexed [b, g, r]
    lo: np.ndarray = field(default_factory=_zeros)
    hi: np.ndarray = field(default_factory=_ones)


@dataclass
class StageMatrix:
    matrix: np.ndarray                     # (3, 4); the last column is an offset


@dataclass
class StageCDL:
    slope: np.ndarray = field(default_factory=_ones)
    offset: np.ndarray = field(default_factory=_zeros)
    power: np.ndarray = field(default_factory=_ones)
    saturation: float = 1.0
    clamp: bool = False                    # True: ASC v1.2 clamping; False: OpenColorIO "no clamp"


@dataclass
class LUT:
    title: str = ""
    stages: list = field(default_factory=list)

    def validate(self):
        if not self.stages:
            raise LUTParseError("The file contains no LUT data.")
        for s in self.stages:
            if isinstance(s, Stage1D):
                if s.table.ndim != 2 or s.table.shape[1] != 3 or len(s.table) < 2:
                    raise LUTParseError("Invalid 1D LUT shape %s." % (s.table.shape,))
                if s.half_domain and len(s.table) != 65536:
                    raise LUTParseError("A half-float domain 1D LUT needs 65536 entries.")
                if np.any(s.hi <= s.lo):
                    raise LUTParseError("Input range maximum must be greater than minimum.")
            elif isinstance(s, Stage3D):
                n = s.table.shape[0]
                if s.table.shape != (n, n, n, 3) or n < 2:
                    raise LUTParseError("Invalid 3D LUT shape %s." % (s.table.shape,))
                if np.any(s.hi <= s.lo):
                    raise LUTParseError("Input range maximum must be greater than minimum.")
            elif isinstance(s, StageMatrix):
                if s.matrix.shape != (3, 4):
                    raise LUTParseError("Invalid matrix shape %s." % (s.matrix.shape,))
            if not np.all(np.isfinite(getattr(s, "table", np.zeros(1)))):
                raise LUTParseError("The LUT contains NaN or infinite values.")
        return self


def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _name(path):
    return os.path.splitext(os.path.basename(path))[0]


def _read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _cube_root(count, what):
    n = round(count ** (1.0 / 3.0))
    if n < 2 or n ** 3 != count:
        raise LUTParseError("%s: %d entries is not a cube size." % (what, count))
    return n


def blue_fastest_to_table(rows, n):
    """Rows ordered with blue varying fastest (r slowest) -> table [b, g, r]."""
    return np.ascontiguousarray(_f32(rows).reshape(n, n, n, 3).transpose(2, 1, 0, 3))


def red_fastest_to_table(rows, n):
    """Rows ordered with red varying fastest (b slowest) -> table [b, g, r]."""
    return _f32(rows).reshape(n, n, n, 3)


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

    LUT_1D_SIZE, LUT_3D_SIZE (alone or both: the 1D LUT is then a shaper
    applied before the 3D LUT, as Resolve writes them), DOMAIN_MIN / DOMAIN_MAX,
    LUT_1D_INPUT_RANGE and LUT_3D_INPUT_RANGE.
    """
    title = ""
    size1d = size3d = None
    domain_min = domain_max = None
    range1d = range3d = None
    rows = []

    for line_no, raw in enumerate(_read_text(path).splitlines(), 1):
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

    data = _f32(rows)
    lut = LUT(title=title or _name(path))
    domain = (_f32(domain_min or (0, 0, 0)), _f32(domain_max or (1, 1, 1)))

    if size1d:
        s = Stage1D(data[:size1d])
        data = data[size1d:]
        if range1d:
            s.lo[:], s.hi[:] = range1d
        elif not size3d:
            s.lo, s.hi = domain
        lut.stages.append(s)
    if size3d:
        s = Stage3D(red_fastest_to_table(data, size3d))
        if range3d:
            s.lo[:], s.hi[:] = range3d
        else:
            s.lo, s.hi = domain
        lut.stages.append(s)
    return [lut.validate()]


# --------------------------------------------------------------------------- .3dl


def _likely_bit_depth_max(value):
    """OpenColorIO's guess of a .3dl bit depth from its largest code value."""
    for depth in (8, 10, 12, 14, 16):
        if value <= 2 ** depth * 2 - 1:
            return 2 ** (16 if depth == 14 else depth) - 1
    return 2 ** 16 - 1


def parse_3dl(path):
    """Autodesk Flame / Lustre .3dl: integer codes, blue fastest, optional shaper line."""
    shaper, rows = None, []
    for line_no, raw in enumerate(_read_text(path).splitlines(), 1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        if tokens[0].startswith("<"):
            raise LUTParseError("This looks like an XML file, not a .3dl.")
        try:
            ints = [int(t) for t in tokens]
        except ValueError:
            continue  # keywords such as 3DMESH, Mesh, LUT8, gamma
        if len(ints) > 3:
            if shaper is not None:
                raise LUTParseError("Line %d: more than one shaper line." % line_no)
            shaper = ints
        elif len(ints) == 3:
            rows.append(ints)
        else:
            raise LUTParseError("Line %d: expected 3 values." % line_no)

    if not rows:
        raise LUTParseError("No 3D LUT data found.")
    lut = LUT(title=_name(path))
    if shaper is not None:
        top = max(shaper)
        if top < 128:
            raise LUTParseError("The shaper values are too small for a .3dl file.")
        scale = _likely_bit_depth_max(top)
        step = scale / (len(shaper) - 1)
        if any(abs(i * step - v) >= 2 for i, v in enumerate(shaper)):
            lut.stages.append(Stage1D(np.repeat(_f32(shaper)[:, None] / scale, 3, axis=1)))
    top = max(max(r) for r in rows)
    if top < 128:
        raise LUTParseError("The LUT values are too small for a .3dl file.")
    n = _cube_root(len(rows), ".3dl")
    lut.stages.append(Stage3D(blue_fastest_to_table(_f32(rows) / _likely_bit_depth_max(top), n)))
    return [lut.validate()]


# --------------------------------------------------------------------------- Sony Imageworks


def parse_spi1d(path):
    header, values, in_block = {}, [], False
    for raw in _read_text(path).splitlines():
        line = raw.strip()
        if not line:
            continue
        if not in_block:
            if line.startswith("{"):
                in_block = True
                continue
            parts = line.split()
            header[parts[0].lower()] = parts[1:]
        elif line.startswith("}"):
            break
        else:
            values.append([float(v) for v in line.split()])
    try:
        length = int(header["length"][0])
        comps = int(header.get("components", ["1"])[0])
        lo, hi = (float(v) for v in header.get("from", ["0", "1"])[:2])
    except (KeyError, ValueError, IndexError):
        raise LUTParseError("Missing or invalid Length / Components / From header.")
    if comps not in (1, 2, 3) or any(len(v) != comps for v in values) or len(values) != length:
        raise LUTParseError("Expected %d rows of %d values." % (length, comps))
    data = _f32(values)
    if comps == 1:
        data = np.repeat(data, 3, axis=1)
    elif comps == 2:
        data = np.concatenate([data, np.zeros((length, 1), np.float32)], axis=1)
    return [LUT(_name(path), [Stage1D(data, _f32([lo] * 3), _f32([hi] * 3))]).validate()]


def parse_spi3d(path):
    lines = [l.split() for l in _read_text(path).splitlines() if l.strip()]
    if not lines or lines[0][0].upper() != "SPILUT":
        raise LUTParseError("Expected 'SPILUT' on the first line.")
    try:
        sizes = [int(v) for v in lines[2][:3]]
    except (IndexError, ValueError):
        raise LUTParseError("Invalid size line.")
    n = sizes[0]
    if sizes != [n, n, n] or n < 2:
        raise LUTParseError("Only cubes with equal sizes are supported.")
    table = np.zeros((n, n, n, 3), np.float32)
    seen = np.zeros((n, n, n), bool)
    for parts in lines[3:]:
        if seen.all():
            break
        ri, gi, bi = (int(v) for v in parts[:3])
        table[bi, gi, ri] = [float(v) for v in parts[3:6]]
        seen[bi, gi, ri] = True
    if not seen.all():
        raise LUTParseError("Missing 3D LUT entries.")
    return [LUT(_name(path), [Stage3D(table)]).validate()]


def parse_spimtx(path):
    try:
        v = [float(t) for t in _read_text(path).split()]
    except ValueError:
        raise LUTParseError("Invalid number in matrix.")
    if len(v) != 12:
        raise LUTParseError("A .spimtx file holds 12 numbers; found %d." % len(v))
    m = _f32(v).reshape(3, 4)
    m[:, 3] /= 65535.0  # offsets are written in 16-bit code values
    return [LUT(_name(path), [StageMatrix(m)]).validate()]


# --------------------------------------------------------------------------- Cinespace .csp


def _csp_spline(stims, values, xs):
    """The cubic interpolation Cinespace uses for preluts (ported from OpenColorIO)."""
    s, f = np.asarray(stims, np.float64), np.asarray(values, np.float64)
    n = len(s)
    coef = np.zeros((n - 1, 4))
    if n == 2:
        coef[0] = [f[0], f[1] - f[0], 0, 0]
    else:
        for i in range(n - 1):
            f0, f1 = f[i], f[i + 1]
            delta = s[i + 1] - s[i]
            if i == 0:
                dfdx1 = (f[i + 2] - f0) / (1 + (s[i + 2] - s[i + 1]) / delta)
                coef[i] = [f0, -2 * f0 + 2 * f1 - dfdx1, f0 - f1 + dfdx1, 0]
            elif i == n - 2:
                dfdx0 = (f1 - f[i - 1]) / (1 + (s[i] - s[i - 1]) / delta)
                coef[i] = [f0, dfdx0, -f0 + f1 - dfdx0, 0]
            else:
                dfdx0 = (f1 - f[i - 1]) / (1 + (s[i] - s[i - 1]) / delta)
                dfdx1 = (f[i + 2] - f0) / (1 + (s[i + 2] - s[i + 1]) / delta)
                coef[i] = [f0, dfdx0, -3 * f0 - 2 * dfdx0 + 3 * f1 - dfdx1,
                           2 * f0 + dfdx0 - 2 * f1 + dfdx1]
    seg = np.clip(np.searchsorted(s, xs, side="right") - 1, 0, n - 2)
    z = (xs - s[seg]) / (s[seg + 1] - s[seg])
    a, b, c, d = coef[seg].T
    y = a + z * (b + z * (c + d * z))
    y = np.where(xs < s[0], f[0], y)
    return np.where(xs > s[-1], f[-1], y)


def parse_csp(path):
    lines = [l.strip() for l in _read_text(path).splitlines() if l.strip()]
    if not lines or not lines[0].upper().startswith("CSPLUTV100"):
        raise LUTParseError("Expected 'CSPLUTV100' on the first line.")
    kind = lines[1].upper()[:2]
    if kind not in ("1D", "3D"):
        raise LUTParseError("Only 1D and 3D .csp files are supported.")
    i = 2
    if lines[i].upper().startswith("BEGIN METADATA"):
        while not lines[i].upper().startswith("END METADATA"):
            i += 1
        i += 1

    try:
        prelut = []
        for _ in range(3):
            count = int(lines[i])
            i += 1
            if count >= 2:
                xs, ys = _f32(lines[i].split()), _f32(lines[i + 1].split())
                i += 2
                if len(xs) != count or len(ys) != count:
                    raise LUTParseError("Prelut has the wrong number of points.")
            else:
                xs, ys = _f32([0, 1]), _f32([0, 1])
            prelut.append((xs, ys))

        lut = LUT(title=_name(path))
        if any(not np.allclose(xs, ys, rtol=1e-6, atol=0) for xs, ys in prelut):
            samples = 65536
            table = np.empty((samples, 3), np.float32)
            lo, hi = np.empty(3, np.float32), np.empty(3, np.float32)
            for c, (xs, ys) in enumerate(prelut):
                lo[c], hi[c] = xs[0], xs[-1]
                grid = np.linspace(lo[c], hi[c], samples, dtype=np.float64)
                table[:, c] = _csp_spline(xs, ys, grid)
            lut.stages.append(Stage1D(table, lo, hi))

        if kind == "1D":
            count = int(lines[i])
            rows = [[float(v) for v in l.split()] for l in lines[i + 1:i + 1 + count]]
            lut.stages.append(Stage1D(_f32(rows)))
        else:
            n = int(lines[i].split()[0])
            if lines[i].split()[:3] != [str(n)] * 3:
                raise LUTParseError("Only cubes with equal sizes are supported.")
            rows = [[float(v) for v in l.split()] for l in lines[i + 1:i + 1 + n ** 3]]
            if len(rows) != n ** 3:
                raise LUTParseError("Missing 3D LUT entries.")
            lut.stages.append(Stage3D(red_fastest_to_table(rows, n)))
    except (IndexError, ValueError):
        raise LUTParseError("The file ends early or holds an invalid number.")
    return [lut.validate()]


# --------------------------------------------------------------------------- .lut (Houdini or Discreet)


def parse_houdini(path):
    text = _read_text(path)
    head, sep, body = text.partition("LUT:")
    if not sep:
        raise LUTParseError("No 'LUT:' line found.")
    header = {}
    for line in head.splitlines():
        parts = line.split()
        if parts:
            header[parts[0].lower()] = parts[1:]
    kind = header.get("type", ["?"])[0].lower()
    lo, hi = (float(v) for v in header.get("from", ["0", "1"])[:2])

    blocks, name = {}, None
    for word in body.split():
        if name is None:
            if word == "{":
                name = "3d"
            elif word.endswith("{"):
                name = word[:-1].lower()
            else:
                name = word.lower()
                continue
            blocks[name] = []
        elif word == "}":
            name = None
        elif word == "{":
            blocks[name] = []
        else:
            blocks[name].append(float(word))

    lut = LUT(title=_name(path))
    rng = (_f32([lo] * 3), _f32([hi] * 3))
    if kind in ("c", "rgb"):
        if "rgb" in blocks:
            table = np.repeat(_f32(blocks["rgb"])[:, None], 3, axis=1)
        elif all(c in blocks for c in "rgb"):
            table = np.stack([_f32(blocks[c]) for c in "rgb"], axis=1)
        else:
            raise LUTParseError("No RGB {} block found.")
        lut.stages.append(Stage1D(table, *rng))
    elif kind in ("3d", "3d+1d"):
        if kind == "3d+1d":
            if "pre" not in blocks:
                raise LUTParseError("A 3D+1D LUT needs a Pre {} block.")
            lut.stages.append(Stage1D(np.repeat(_f32(blocks["pre"])[:, None], 3, axis=1), *rng))
        values = _f32(blocks.get("3d", []))
        lut.stages.append(Stage3D(red_fastest_to_table(values, _cube_root(len(values) // 3, "3D LUT"))))
    else:
        raise LUTParseError("Unsupported Houdini LUT type '%s'." % kind)
    return [lut.validate()]


_DEPTH_FROM_SIZE = {256: 255, 1024: 1023, 4096: 4095, 65536: 65535}


def parse_discreet(path):
    """Autodesk Discreet 1D .lut / .1dl: integer tables, 1, 3 or 4 of them."""
    lines = [l.strip() for l in _read_text(path).splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    if not lines:
        raise LUTParseError("Empty file.")
    out_max, half_out = None, False
    if lines[0][0].isdigit():
        tables, length, values = 1, 256, " ".join(lines).split()
    else:
        parts = lines[0].split()
        if parts[0].upper() != "LUT:" or len(parts) < 3:
            raise LUTParseError("Expected 'LUT: tables length' on the first line.")
        tables, length = int(parts[1]), int(parts[2])
        if tables not in (1, 3, 4) or length not in _DEPTH_FROM_SIZE:
            raise LUTParseError("Unsupported table count or length.")
        if len(parts) > 3:
            depth = re.match(r"(\d+)([fF]?)", parts[3])
            if not depth or int(depth.group(1)) not in _DEPTH_FROM_SIZE:
                raise LUTParseError("Unsupported output depth '%s'." % parts[3])
            out_max = _DEPTH_FROM_SIZE[int(depth.group(1))]
            half_out = out_max == 65535 and bool(depth.group(2))
        values = " ".join(lines[1:]).split()
    try:
        data = np.array([int(v) for v in values], dtype=np.int64)
    except ValueError:
        raise LUTParseError("Tables must hold whole numbers.")
    if len(data) != tables * length:
        raise LUTParseError("Expected %d values, found %d." % (tables * length, len(data)))

    if out_max is None:
        # The output depth can be named in the file name, as in "12to10log.lut".
        m = re.search(r"to(8|10|12|16f?|32f)", os.path.basename(path).lower())
        if m and m.group(1) != "32f":
            out_max = {"8": 255, "10": 1023, "12": 4095, "16": 65535, "16f": 65535}[m.group(1)]
            half_out = m.group(1) == "16f"
        else:
            out_max = _DEPTH_FROM_SIZE[length]

    data = data.reshape(tables, length)[[0, min(1, tables - 1), min(2, tables - 1)]].T
    if half_out:
        table = data.astype(np.uint16).view(np.float16).astype(np.float32)
    else:
        table = data.astype(np.float32) / out_max
    half_in = length == 65536
    if half_in:
        # A 65536-entry table is indexed by the half-float bit pattern of the input.
        # Entries for infinity and NaN codes are never sampled (inputs are clamped
        # to ±65504), so give them the neighbouring finite value.
        table[0x7C00:0x8000] = table[0x7BFF]
        table[0xFC00:] = table[0xFBFF]
    table = np.nan_to_num(table, nan=0.0, posinf=65504.0, neginf=-65504.0)
    return [LUT(_name(path), [Stage1D(table, half_domain=half_in)]).validate()]


def parse_lut(path):
    head = _read_text(path).lstrip()[:200].lower()
    if head.startswith("version"):
        return parse_houdini(path)
    return parse_discreet(path)


# --------------------------------------------------------------------------- Nuke .vf


def parse_vf(path):
    lines = _read_text(path).splitlines()
    if not lines or not lines[0].startswith("#Inventor V2.1 ascii"):
        raise LUTParseError("Expected '#Inventor V2.1 ascii' on the first line.")
    size, transform, rows, in_data = None, None, [], False
    for line in lines[1:]:
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if in_data:
            rows.append([float(v) for v in parts[:3]])
        elif parts[0] == "grid_size":
            size = [int(v) for v in parts[1:4]]
        elif parts[0] == "global_transform":
            transform = _f32(parts[1:17])
        elif parts[0] == "data":
            in_data = True
    if not size or size != [size[0]] * 3 or len(rows) != size[0] ** 3:
        raise LUTParseError("Missing or invalid grid_size or data.")
    n = size[0]
    lut = LUT(title=_name(path))
    if transform is not None and len(transform) == 16:
        # Nuke divides the matrix by the grid size; OpenColorIO undoes it.
        m = transform.reshape(4, 4).copy()
        m[:, :3] *= n
        lut.stages.append(StageMatrix(m[:3].copy()))
    lut.stages.append(Stage3D(blue_fastest_to_table(rows, n)))
    return [lut.validate()]


# --------------------------------------------------------------------------- Panasonic .vlt


def _order_score(rows, n, convert, signed=False, channels=(0, 1, 2)):
    """How well each output channel follows its own input axis (identity-like LUTs score 3).

    Unsigned, an inverting LUT scores as well as an identity one; signed, it scores -3."""
    t = convert(rows, n)
    grid = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")  # [b, g, r]
    coords = (grid[2], grid[1], grid[0])
    score = 0.0
    for c in channels:
        x, y = coords[c].ravel().astype(float), t[..., c].ravel().astype(float)
        if y.std() > 0:
            r = np.corrcoef(x, y)[0, 1]
            score += r if signed else abs(r)
    return score


def parse_vlt(path):
    """Panasonic VARICAM .vlt: LUT_3D_SIZE header, 12-bit integer RGB rows."""
    size, rows = None, []
    for raw in _read_text(path).splitlines():
        parts = raw.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0].upper() == "LUT_3D_SIZE":
            size = int(parts[1])
        elif parts[0][0].isdigit():
            rows.append([float(v) for v in parts[:3]])
    if size is None or len(rows) != size ** 3:
        raise LUTParseError("Expected LUT_3D_SIZE and %s rows." % ("N³" if size is None else size ** 3))
    data = _f32(rows) / 4095.0
    # The manual's example has red varying fastest, as in .cube. Check the data
    # agrees, and fall back to blue fastest if it clearly fits better.
    convert = red_fastest_to_table
    if _order_score(data, size, blue_fastest_to_table) > _order_score(data, size, red_fastest_to_table) + 0.1:
        convert = blue_fastest_to_table
    return [LUT(_name(path), [Stage3D(convert(data, size))]).validate()]


# --------------------------------------------------------------------------- ASC CDL


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _child(elem, *names):
    for c in elem:
        if _local(c.tag) in names:
            return c
    return None


def _triple(elem, name, default):
    e = _child(elem, name) if elem is not None else None
    if e is None or not (e.text or "").strip():
        return _f32(default)
    v = [float(t) for t in e.text.split()]
    if len(v) != 3:
        raise LUTParseError("<%s> needs 3 values." % name)
    return _f32(v)


def parse_cdl(path):
    """ASC CDL: .cc (one correction), .ccc (collection), .cdl (decision list)."""
    try:
        root = ET.fromstring(_read_text(path).strip())
    except ET.ParseError as e:
        raise LUTParseError("Invalid XML: %s" % e)
    corrections = [e for e in root.iter() if _local(e.tag) == "ColorCorrection"]
    if not corrections:
        raise LUTParseError("No ColorCorrection found.")
    luts = []
    for i, cc in enumerate(corrections):
        sop = _child(cc, "SOPNode", "ASC_SOP")
        sat_node = _child(cc, "SatNode", "SATNode", "ASC_SAT")
        sat = _child(sat_node, "Saturation") if sat_node is not None else None
        stage = StageCDL(
            slope=_triple(sop, "Slope", (1, 1, 1)),
            offset=_triple(sop, "Offset", (0, 0, 0)),
            power=_triple(sop, "Power", (1, 1, 1)),
            saturation=float(sat.text) if sat is not None and (sat.text or "").strip() else 1.0,
        )
        name = cc.get("id") or ("%s %d" % (_name(path), i + 1) if len(corrections) > 1 else _name(path))
        luts.append(LUT(name, [stage]).validate())
    return luts


# --------------------------------------------------------------------------- LUT images


def _layouts(w, h):
    """Every way a w×h image can hold a 3D LUT. Each yields (name, n, fn(pixels) -> rows),
    where pixels are in reading order (row 0 at the top) and rows are red-fastest."""
    out = []
    level = round(w ** (1.0 / 3.0))
    if w == h and level ** 3 == w and level >= 2:
        n = level * level
        # Hald CLUT: entries in reading order.
        out.append(("Hald CLUT", n, lambda p, n=n: p.reshape(-1, 3)))
        # Square grid of tiles (GPUImage "lookup.png"): blue picks the tile.
        def tiled(p, n=n, k=level):
            t = p.reshape(k, n, k, n, 3)  # [tile row, g, tile col, r]
            return t.transpose(0, 2, 1, 3, 4).reshape(-1, 3)  # b = tile row * k + tile col
        out.append(("tiled LUT image", n, tiled))
    if w == h * h and h >= 2:
        n = h  # horizontal strip: slices side by side, red across, green down
        out.append(("LUT strip", n, lambda p, n=n: p.reshape(n, n, n, 3).transpose(1, 0, 2, 3).reshape(-1, 3)))
    if h == w * w and w >= 2:
        n = w  # vertical strip: slices stacked
        out.append(("LUT strip", n, lambda p: p.reshape(-1, 3)))
    return out


def lut_from_image_pixels(pixels, title=""):
    """Build a LUT from an image that stores one (Hald CLUT, strip or tiled layout).

    pixels: (H, W, >=3) float array in reading order (row 0 is the top row),
    values already decoded to 0-1 without any colour conversion.
    """
    h, w = pixels.shape[:2]
    rgb = np.ascontiguousarray(pixels[..., :3], dtype=np.float32)
    candidates = _layouts(w, h)
    if not candidates:
        raise LUTParseError(
            "This %dx%d image is not a LUT image. Supported: Hald CLUT (square, side = "
            "level³), strips (N² × N or N × N²) and square tile grids (GPUImage)." % (w, h))
    # Try every layout, upright and flipped (strips and tiles are written with
    # green running down or up). The right one has each output channel following
    # its own input axis; among equally good ones (a strip and its flip), take
    # the one in which green rises with its input, as in nearly every LUT.
    best = None
    for name, n, unpack in candidates:
        for flip in ((False,) if name.startswith("Hald") else (False, True)):
            rows = unpack(rgb[::-1] if flip else rgb)
            key = (round(_order_score(rows, n, red_fastest_to_table), 2),
                   _order_score(rows, n, red_fastest_to_table, True, (1,)), not flip)
            if best is None or key > best[0]:
                best = (key, name, n, rows)
    _, name, n, rows = best
    return LUT(title or name, [Stage3D(red_fastest_to_table(rows, n))]).validate()


# Kept for files and code written against version 0.1.
def hald_from_pixels(pixels):
    return lut_from_image_pixels(pixels)


# --------------------------------------------------------------------------- registry

TEXT_PARSERS = {
    ".cube": parse_cube,
    ".3dl": parse_3dl,
    ".spi1d": parse_spi1d,
    ".spi3d": parse_spi3d,
    ".spimtx": parse_spimtx,
    ".csp": parse_csp,
    ".lut": parse_lut,
    ".1dl": parse_discreet,
    ".vf": parse_vf,
    ".vlt": parse_vlt,
    ".cc": parse_cdl,
    ".ccc": parse_cdl,
    ".cdl": parse_cdl,
}

IMAGE_EXTENSIONS = {".png", ".tif", ".tiff", ".exr", ".bmp", ".tga", ".jpg", ".jpeg"}
HALD_EXTENSIONS = IMAGE_EXTENSIONS  # name used by version 0.1


def parse_text_file(path):
    ext = os.path.splitext(path)[1].lower()
    parser = TEXT_PARSERS.get(ext)
    if parser is None:
        raise LUTParseError("Unsupported LUT format: %s" % ext)
    try:
        return parser(path)
    except (ValueError, IndexError, KeyError) as e:
        raise LUTParseError("Malformed %s file (%s)." % (ext, e))
