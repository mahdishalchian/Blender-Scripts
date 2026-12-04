"""Turn a parsed LUT into a compositor node group.

Everything the LUT needs is stored in the group itself: LUT tables become
32-bit float images packed into the .blend file, and the lookup is done with
ordinary compositor nodes. A .blend file with the group renders the same on
a computer that does not have this add-on.

How a 3D LUT is looked up
-------------------------
An N×N×N table is stored as a grid of N×N slices, one per blue value, K
slices to a row (K = ceil(sqrt(N))), so the image stays small enough for any
GPU: 585×585 pixels for N = 65. In slice b, pixel (r, g) holds the output for
input (r, g, b). For an input colour:

    slice s     = floor(b*(N-1)) and s+1
    column, row = s mod K, floor(s / K)
    u = (column*N + r*(N-1) + 0.5) / (K*N)
    v = (row*N    + g*(N-1) + 0.5) / (rows*N)

Map UV with bilinear interpolation blends red and green inside a slice; the
two slices around the blue value are sampled and mixed by the fractional part
of b*(N-1). This is trilinear interpolation, as in most grading applications.

How a 1D LUT is looked up
-------------------------
M samples are stored in rows of up to 4096 pixels. Consecutive rows share
their end sample, so bilinear interpolation never has to cross a row. Each
channel is sampled separately at index t*(M-1), or, for a half-float domain
LUT, at the input's half-float code: within each power of two the code is
linear in the value, so interpolating between codes is exact.

Matrices and ASC CDL are built from Math nodes and need no image.
"""

import math

import bpy
import numpy as np

from .parsers import Stage1D, Stage3D, StageCDL, StageMatrix

GROUP_TAG = "lut_node"
INPUT_SPACE_NODE = "LUT Input Space"
OUTPUT_SPACE_NODE = "LUT Output Space"
STRENGTH_SOCKET = "Strength"

ROW_1D = 4096  # widest 1D image row
COL = 200  # horizontal spacing between node columns
ROW = 280  # vertical spacing between channel rows
LUMA = (0.2126, 0.7152, 0.0722)  # Rec.709 weights used by ASC CDL saturation


# --------------------------------------------------------------------------- images


def _make_image(name, rgb_rows):
    """rgb_rows: (H, W, 3) float array, row 0 is the bottom row (Blender's order)."""
    h, w = rgb_rows.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = rgb_rows
    img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "NONE"
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    # Packing a generated float image stores it as OpenEXR, so no precision is lost.
    img.pack()
    return img


def grid_3d(table):
    """Lay out a [b, g, r] table as a grid of slices. Returns (rows, K, slice rows)."""
    n = table.shape[0]
    k = math.ceil(math.sqrt(n))
    rows = math.ceil(n / k)
    img = np.zeros((rows * n, k * n, 3), np.float32)
    for s in range(n):
        col, row = s % k, s // k
        img[row * n:(row + 1) * n, col * n:(col + 1) * n] = table[s]  # [g, r]
    return img, k, rows


def rows_1d(table):
    """Lay out an (M, 3) table in rows of up to ROW_1D samples, each row
    starting with the previous row's last sample. Returns (rows, width)."""
    m = len(table)
    if m <= ROW_1D:
        return table.reshape(1, m, 3), m
    step = ROW_1D - 1
    h = math.ceil((m - 1) / step)
    img = np.empty((h, ROW_1D, 3), np.float32)
    for k in range(h):
        part = table[k * step:k * step + ROW_1D]
        img[k, :len(part)] = part
        img[k, len(part):] = table[-1]
    return img, ROW_1D


# --------------------------------------------------------------------------- node helpers


class _Builder:
    def __init__(self, tree):
        self.tree = tree
        self.nodes = tree.nodes
        self.links = tree.links

    def node(self, bl_idname, x, y, label=None, **props):
        n = self.nodes.new(bl_idname)
        n.location = (x, y)
        if label:
            n.label = label
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link_or_set(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, a, b=None, c=None, x=0, y=0, clamp=False):
        n = self.node("ShaderNodeMath", x, y, operation=op, use_clamp=clamp)
        n.hide = True
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.link_or_set(v, n.inputs[i])
        return n.outputs[0]

    def to_unit(self, value, lo, hi, x, y):
        """Map [lo, hi] to [0, 1] and clamp."""
        n = self.node("ShaderNodeMapRange", x, y, clamp=True)
        n.hide = True
        n.inputs["From Min"].default_value = float(lo)
        n.inputs["From Max"].default_value = float(hi)
        n.inputs["To Min"].default_value = 0.0
        n.inputs["To Max"].default_value = 1.0
        self.links.new(value, n.inputs["Value"])
        return n.outputs["Result"]

    def uv(self, u, v, x, y):
        n = self.node("ShaderNodeCombineXYZ", x, y)
        n.hide = True
        self.link_or_set(u, n.inputs["X"])
        self.link_or_set(v, n.inputs["Y"])
        # Map UV multiplies its result by the UV's Z component (a mask, from the
        # days of the UV render pass), so it must be 1.
        n.inputs["Z"].default_value = 1.0
        return n.outputs[0]

    def sample(self, image_socket, uv, x, y):
        n = self.node("CompositorNodeMapUV", x, y)
        n.hide = True
        self.links.new(image_socket, n.inputs["Image"])
        self.links.new(uv, n.inputs["UV"])
        n.inputs["Interpolation"].default_value = "Bilinear"
        n.inputs["Extension X"].default_value = "Extend"
        n.inputs["Extension Y"].default_value = "Extend"
        return n.outputs["Image"]

    def separate(self, color, x, y):
        n = self.node("CompositorNodeSeparateColor", x, y, mode="RGB")
        n.hide = True
        self.links.new(color, n.inputs["Image"])
        return n.outputs

    def mix(self, factor, a, b, x, y):
        n = self.node("ShaderNodeMix", x, y, data_type="RGBA", blend_type="MIX", clamp_factor=True)
        n.hide = True
        # The Mix node has a socket of each type under the same name, so go by identifier.
        ins = {s.identifier: s for s in n.inputs}
        self.link_or_set(factor, ins["Factor_Float"])
        self.links.new(a, ins["A_Color"])
        self.links.new(b, ins["B_Color"])
        return next(s for s in n.outputs if s.identifier == "Result_Color")

    def texture(self, image, x, y, label):
        return self.node("CompositorNodeImage", x, y, label=label, image=image).outputs["Image"]

    def frame(self, label, nodes_before):
        """Put every node added since ``nodes_before`` in a labelled frame."""
        fr = self.nodes.new("NodeFrame")
        fr.label = label
        fr.label_size = 16
        for n in list(self.nodes)[nodes_before:]:
            if n is not fr and n.parent is None:
                where = n.location_absolute.copy()
                n.parent = fr
                n.location_absolute = where
        return fr


# --------------------------------------------------------------------------- stages


def _half_index(b, x, px, py):
    """Fractional half-float code of x: within a power of two 2^e the code is
    (e+14)*1024 + |x| * 2^(10-e), with e >= -14 covering the denormals."""
    m = b.math
    a = m("MINIMUM", m("ABSOLUTE", x, x=px, y=py), 65504.0, x=px, y=py - 30)
    e = m("FLOOR", m("LOGARITHM", m("MAXIMUM", a, 2.0 ** -14, x=px + COL, y=py), 2.0,
                     x=px + COL, y=py - 30), x=px + COL, y=py - 60)
    scale = m("POWER", 2.0, m("SUBTRACT", 10.0, e, x=px + COL * 2, y=py), x=px + COL * 2, y=py - 30)
    code = m("MULTIPLY_ADD", a, scale, m("MULTIPLY_ADD", e, 1024.0, 14336.0, x=px + COL * 2, y=py - 60),
             x=px + COL * 3, y=py)
    negative = m("LESS_THAN", x, 0.0, x=px + COL * 3, y=py - 30)
    return m("MULTIPLY_ADD", negative, 32768.0, code, x=px + COL * 3, y=py - 60)


def _stage_1d(b, stage, name, rgb, x):
    img_rows, w = rows_1d(stage.table)
    h = img_rows.shape[0]
    m = len(stage.table)
    tex = b.texture(_make_image(name, img_rows), x, ROW, "1D LUT")
    out = []
    for c in range(3):
        y = -ROW * c
        if stage.half_domain:
            idx = _half_index(b, rgb[c], x + COL, y)
        else:
            idx = b.math("MULTIPLY", b.to_unit(rgb[c], stage.lo[c], stage.hi[c], x + COL, y),
                         m - 1, x=x + COL * 2, y=y)
        px = x + COL * 5
        if h == 1:
            u = b.math("MULTIPLY_ADD", idx, 1.0 / w, 0.5 / w, x=px, y=y)
            v = 0.5
        else:
            step = w - 1
            row = b.math("MINIMUM", b.math("FLOOR", b.math("DIVIDE", idx, step, x=px, y=y),
                                            x=px, y=y - 30), h - 1, x=px, y=y - 60)
            within = b.math("MULTIPLY_ADD", row, -step, idx, x=px + COL, y=y)
            u = b.math("MULTIPLY_ADD", within, 1.0 / w, 0.5 / w, x=px + COL, y=y - 30)
            v = b.math("MULTIPLY_ADD", row, 1.0 / h, 0.5 / h, x=px + COL, y=y - 60)
        col = b.sample(tex, b.uv(u, v, x + COL * 7, y), x + COL * 7, y - 30)
        out.append(b.separate(col, x + COL * 8, y)[c])
    return out, x + COL * 9


def _stage_3d(b, stage, name, rgb, x):
    img_rows, k, slice_rows = grid_3d(stage.table)
    n = stage.table.shape[0]
    w, h = float(k * n), float(slice_rows * n)
    tex = b.texture(_make_image(name, img_rows), x, ROW, "3D LUT")
    r, g, bl = (b.to_unit(rgb[c], stage.lo[c], stage.hi[c], x + COL, -ROW * c) for c in range(3))
    x += COL * 2

    # Texel-centred positions of red and green inside a slice, in pixels.
    r_px = b.math("MULTIPLY_ADD", r, n - 1, 0.5, x=x, y=0)
    g_px = b.math("MULTIPLY_ADD", g, n - 1, 0.5, x=x, y=-ROW)

    # Blue picks two neighbouring slices and the blend factor between them.
    b_scaled = b.math("MULTIPLY", bl, n - 1, x=x, y=-ROW * 2)
    b0 = b.math("FLOOR", b_scaled, x=x, y=-ROW * 2 - 30)
    frac = b.math("SUBTRACT", b_scaled, b0, x=x, y=-ROW * 2 - 60)
    b1 = b.math("MINIMUM", b.math("ADD", b0, 1.0, x=x + COL, y=-ROW * 2), n - 1, x=x + COL, y=-ROW * 2 - 30)

    x += COL * 2
    samples = []
    for i, s in enumerate((b0, b1)):
        y = -ROW * i
        row = b.math("FLOOR", b.math("DIVIDE", s, k, x=x, y=y), x=x, y=y - 30)
        col = b.math("MULTIPLY_ADD", row, -k, s, x=x, y=y - 60)
        u = b.math("DIVIDE", b.math("MULTIPLY_ADD", col, n, r_px, x=x + COL, y=y), w, x=x + COL, y=y - 30)
        v = b.math("DIVIDE", b.math("MULTIPLY_ADD", row, n, g_px, x=x + COL, y=y - 60), h,
                   x=x + COL, y=y - 90)
        samples.append(b.sample(tex, b.uv(u, v, x + COL * 2, y), x + COL * 2, y - 30))

    blended = b.mix(frac, samples[0], samples[1], x + COL * 3, -ROW * 0.5)
    return list(b.separate(blended, x + COL * 4, -ROW * 0.5)[:3]), x + COL * 5


def _stage_matrix(b, stage, rgb, x):
    m = stage.matrix
    out = []
    for i in range(3):
        y = -ROW * i
        acc = float(m[i, 3])
        for j in range(3):
            acc = b.math("MULTIPLY_ADD", rgb[j], float(m[i, j]), acc, x=x + COL * j, y=y)
        out.append(acc)
    return out, x + COL * 3


def _stage_cdl(b, stage, rgb, x):
    v = []
    for c in range(3):
        y = -ROW * c
        t = b.math("MULTIPLY_ADD", rgb[c], float(stage.slope[c]), float(stage.offset[c]),
                   x=x, y=y, clamp=stage.clamp)
        p = float(stage.power[c])
        if p != 1.0:
            if stage.clamp:
                t = b.math("POWER", t, p, x=x + COL, y=y)
            else:
                # OpenColorIO's "no clamp" style leaves values at or below zero unchanged.
                powered = b.math("POWER", b.math("MAXIMUM", t, 0.0, x=x + COL, y=y), p, x=x + COL, y=y - 30)
                positive = b.math("GREATER_THAN", t, 0.0, x=x + COL, y=y - 60)
                t = b.math("MULTIPLY_ADD", b.math("SUBTRACT", powered, t, x=x + COL * 2, y=y),
                           positive, t, x=x + COL * 2, y=y - 30)
        v.append(t)
    x += COL * 3

    sat = float(stage.saturation)
    if sat == 1.0 and not stage.clamp:
        return v, x
    luma = b.math("MULTIPLY_ADD", v[0], LUMA[0],
                  b.math("MULTIPLY_ADD", v[1], LUMA[1], b.math("MULTIPLY", v[2], LUMA[2], x=x, y=-ROW * 3),
                         x=x, y=-ROW * 3 - 30), x=x, y=-ROW * 3 - 60)
    out = [b.math("MULTIPLY_ADD", b.math("SUBTRACT", v[c], luma, x=x + COL, y=-ROW * c), sat, luma,
                  x=x + COL, y=-ROW * c - 30, clamp=stage.clamp) for c in range(3)]
    return out, x + COL * 2


# --------------------------------------------------------------------------- group


def build_node_group(lut, name, input_space="sRGB", output_space="sRGB"):
    """Create and return a CompositorNodeTree group that applies ``lut``."""
    tree = bpy.data.node_groups.new(name, "CompositorNodeTree")
    tree[GROUP_TAG] = 1
    tree.description = "LUT: %s" % (lut.title or name)

    iface = tree.interface
    iface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor")
    strength = iface.new_socket(STRENGTH_SOCKET, in_out="INPUT", socket_type="NodeSocketFloat")
    strength.subtype = "FACTOR"
    strength.min_value, strength.max_value, strength.default_value = 0.0, 1.0, 1.0
    iface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    b = _Builder(tree)
    x = 0
    gin = b.node("NodeGroupInput", x, 0)
    x += COL

    # The compositor works on premultiplied colours; LUTs expect straight ones.
    straight = b.node("CompositorNodePremulKey", x, 0)
    straight.inputs["Type"].default_value = "To Straight"
    b.links.new(gin.outputs["Image"], straight.inputs["Image"])
    straight = straight.outputs["Image"]
    x += COL

    to_lut = b.node("CompositorNodeConvertColorSpace", x, 0, label=INPUT_SPACE_NODE)
    to_lut.name = INPUT_SPACE_NODE
    to_lut.from_color_space = "scene_linear"
    to_lut.to_color_space = input_space
    b.links.new(straight, to_lut.inputs["Image"])
    x += COL * 1.5

    channels = b.separate(to_lut.outputs["Image"], x, 0)
    rgb, alpha = list(channels[:3]), channels[3]
    x += COL

    base = name[:48]
    for i, stage in enumerate(lut.stages):
        first = len(tree.nodes)
        tag = "%s %d" % (base, i + 1)
        if isinstance(stage, Stage1D):
            rgb, x = _stage_1d(b, stage, tag + " 1D", rgb, x)
            label = "1D LUT (half-float input)" if stage.half_domain else "1D LUT"
        elif isinstance(stage, Stage3D):
            rgb, x = _stage_3d(b, stage, tag + " 3D", rgb, x)
            label = "3D LUT %d³" % stage.table.shape[0]
        elif isinstance(stage, StageMatrix):
            rgb, x = _stage_matrix(b, stage, rgb, x)
            label = "Matrix"
        elif isinstance(stage, StageCDL):
            rgb, x = _stage_cdl(b, stage, rgb, x)
            label = "ASC CDL (clamped)" if stage.clamp else "ASC CDL"
        else:
            raise TypeError("Unknown LUT stage %r" % (stage,))
        b.frame(label, first)
        x += COL * 0.5

    comb = b.node("CompositorNodeCombineColor", x, 0, mode="RGB")
    for i, s in enumerate(rgb + [alpha]):
        b.link_or_set(s, comb.inputs[i])
    x += COL

    from_lut = b.node("CompositorNodeConvertColorSpace", x, 0, label=OUTPUT_SPACE_NODE)
    from_lut.name = OUTPUT_SPACE_NODE
    from_lut.from_color_space = output_space
    from_lut.to_color_space = "scene_linear"
    b.links.new(comb.outputs["Image"], from_lut.inputs["Image"])
    x += COL * 1.5

    mixed = b.mix(gin.outputs[STRENGTH_SOCKET], straight, from_lut.outputs["Image"], x, 0)
    x += COL

    premul = b.node("CompositorNodePremulKey", x, 0)
    premul.inputs["Type"].default_value = "To Premultiplied"
    b.links.new(mixed, premul.inputs["Image"])
    x += COL

    gout = b.node("NodeGroupOutput", x, 0)
    b.links.new(premul.outputs["Image"], gout.inputs["Image"])
    return tree


def is_lut_group(tree):
    return tree is not None and tree.get(GROUP_TAG) == 1
