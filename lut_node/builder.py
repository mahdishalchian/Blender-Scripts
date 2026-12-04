"""Turn a parsed LUT into a compositor node group.

Everything the LUT needs is stored in the group itself: the LUT tables become
32-bit float images packed into the .blend file, and the lookup is done with
ordinary compositor nodes. A .blend file with the group renders the same on
a computer that does not have this add-on.

How a 3D LUT is looked up
-------------------------
An N×N×N table is stored as an image N*N wide and N high: N square slices
side by side, one per blue value. In slice b, the pixel (r, g) holds the
output colour for input (r, g, b).

For an input colour:
    u = (b_slice * N + r*(N-1) + 0.5) / (N*N)
    v = (g*(N-1) + 0.5) / N
Map UV with bilinear interpolation blends red and green inside a slice. The
two slices on either side of the blue value are sampled and mixed by the
fractional part of b*(N-1). The result is trilinear interpolation, the same
as most grading applications.

A 1D LUT is an M×1 image, sampled once per channel.
"""

import bpy
import numpy as np

GROUP_TAG = "lut_node"
INPUT_SPACE_NODE = "LUT Input Space"
OUTPUT_SPACE_NODE = "LUT Output Space"
STRENGTH_SOCKET = "Strength"

COL = 220  # horizontal spacing between node columns
ROW = 260  # vertical spacing between channel rows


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


def _image_3d(name, lut3d):
    n = lut3d.shape[0]
    # lut3d is [b, g, r]; the image wants row g, column b*n + r.
    rows = lut3d.transpose(1, 0, 2, 3).reshape(n, n * n, 3)
    return _make_image(name, rows)


def _image_1d(name, lut1d):
    return _make_image(name, lut1d.reshape(1, -1, 3))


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

    def math(self, op, a, b=None, c=None, x=0, y=0):
        n = self.node("ShaderNodeMath", x, y, operation=op)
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
        # The Mix node has a socket of each type under the same name, so go by identifier.
        ins = {s.identifier: s for s in n.inputs}
        self.link_or_set(factor, ins["Factor_Float"])
        self.links.new(a, ins["A_Color"])
        self.links.new(b, ins["B_Color"])
        return next(s for s in n.outputs if s.identifier == "Result_Color")


# --------------------------------------------------------------------------- stages


def _stage_1d(b, image, lo, hi, rgb, x):
    m = image.size[0]
    tex = b.node("CompositorNodeImage", x, ROW * 1.5, label="1D LUT", image=image).outputs["Image"]
    out = []
    for c in range(3):
        y = -ROW * c
        t = b.to_unit(rgb[c], lo[c], hi[c], x + COL, y)
        u = b.math("MULTIPLY_ADD", t, (m - 1) / m, 0.5 / m, x=x + COL * 2, y=y)
        col = b.sample(tex, b.uv(u, 0.5, x + COL * 3, y), x + COL * 4, y)
        out.append(b.separate(col, x + COL * 5, y)[c])
    return out, x + COL * 6


def _stage_3d(b, image, lo, hi, rgb, x):
    n = image.size[1]
    w = float(n * n)
    tex = b.node("CompositorNodeImage", x, ROW * 1.5, label="3D LUT", image=image).outputs["Image"]
    r, g, bl = (b.to_unit(rgb[c], lo[c], hi[c], x + COL, -ROW * c) for c in range(3))
    x += COL * 2

    # Texel-centred coordinates of red (in pixels) and green (normalised).
    r_px = b.math("MULTIPLY_ADD", r, n - 1, 0.5, x=x, y=0)
    v = b.math("MULTIPLY_ADD", g, (n - 1) / n, 0.5 / n, x=x, y=-ROW)

    # Blue picks two neighbouring slices and the blend factor between them.
    b_scaled = b.math("MULTIPLY", bl, n - 1, x=x, y=-ROW * 2)
    b0 = b.math("FLOOR", b_scaled, x=x + COL, y=-ROW * 2)
    frac = b.math("SUBTRACT", b_scaled, b0, x=x + COL * 2, y=-ROW * 2.4)
    b1 = b.math("MINIMUM", b.math("ADD", b0, 1.0, x=x + COL, y=-ROW * 2.4), n - 1, x=x + COL * 2, y=-ROW * 2)

    x += COL * 3
    samples = []
    for i, slice_index in enumerate((b0, b1)):
        y = -ROW * i
        u_px = b.math("MULTIPLY_ADD", slice_index, n, r_px, x=x, y=y)
        u = b.math("DIVIDE", u_px, w, x=x + COL, y=y)
        samples.append(b.sample(tex, b.uv(u, v, x + COL * 2, y), x + COL * 3, y))

    blended = b.mix(frac, samples[0], samples[1], x + COL * 4, -ROW * 0.5)
    return list(b.separate(blended, x + COL * 5, -ROW * 0.5)[:3]), x + COL * 6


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
    x += COL

    channels = b.separate(to_lut.outputs["Image"], x, 0)
    rgb, alpha = list(channels[:3]), channels[3]
    x += COL

    base = name[:50]
    if lut.lut1d is not None:
        img = _image_1d(base + " 1D", lut.lut1d)
        rgb, x = _stage_1d(b, img, lut.lut1d_min, lut.lut1d_max, rgb, x)
    if lut.lut3d is not None:
        img = _image_3d(base + " 3D", lut.lut3d)
        rgb, x = _stage_3d(b, img, lut.lut3d_min, lut.lut3d_max, rgb, x)

    comb = b.node("CompositorNodeCombineColor", x, 0, mode="RGB")
    for i, s in enumerate(rgb + [alpha]):
        b.links.new(s, comb.inputs[i])
    x += COL

    from_lut = b.node("CompositorNodeConvertColorSpace", x, 0, label=OUTPUT_SPACE_NODE)
    from_lut.name = OUTPUT_SPACE_NODE
    from_lut.from_color_space = output_space
    from_lut.to_color_space = "scene_linear"
    b.links.new(comb.outputs["Image"], from_lut.inputs["Image"])
    x += COL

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
