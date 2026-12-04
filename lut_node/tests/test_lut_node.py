"""Tests for the LUT Node add-on.

Renders through Blender's real compositor and compares against a numpy
reference implementation. Run with the bpy module from PyPI:

    pip install bpy==5.3.0
    python lut_node/tests/test_lut_node.py

or inside Blender:

    blender -b --factory-startup --python lut_node/tests/test_lut_node.py
"""

import os
import sys
import tempfile
import traceback

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lut_node import builder, export, parsers  # noqa: E402
import lut_node  # noqa: E402

TMP = tempfile.mkdtemp(prefix="lut_node_test_")
LIN = "Linear Rec.709"  # the scene-linear space of Blender's default config
RNG = np.random.default_rng(1)
DEVICE = os.environ.get("LUT_TEST_DEVICE", "CPU")


# --------------------------------------------------------------------------- reference


def ref_1d(table, lo, hi, rgb):
    m = len(table)
    out = np.empty_like(rgb)
    for c in range(3):
        t = np.clip((rgb[..., c] - lo[c]) / (hi[c] - lo[c]), 0, 1) * (m - 1)
        i0 = np.floor(t).astype(int)
        i1 = np.minimum(i0 + 1, m - 1)
        f = t - i0
        out[..., c] = table[i0, c] * (1 - f) + table[i1, c] * f
    return out


def ref_3d(table, lo, hi, rgb):
    n = table.shape[0]
    t = np.clip((rgb - lo) / (hi - lo), 0, 1) * (n - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    f = t - i0
    out = np.zeros_like(rgb)
    for db in (0, 1):
        for dg in (0, 1):
            for dr in (0, 1):
                ib = (i1 if db else i0)[..., 2]
                ig = (i1 if dg else i0)[..., 1]
                ir = (i1 if dr else i0)[..., 0]
                w = ((f[..., 2] if db else 1 - f[..., 2])
                     * (f[..., 1] if dg else 1 - f[..., 1])
                     * (f[..., 0] if dr else 1 - f[..., 0]))
                out += table[ib, ig, ir] * w[..., None]
    return out


def ref_apply(lut, rgb):
    if lut.lut1d is not None:
        rgb = ref_1d(lut.lut1d, lut.lut1d_min, lut.lut1d_max, rgb)
    if lut.lut3d is not None:
        rgb = ref_3d(lut.lut3d, lut.lut3d_min, lut.lut3d_max, rgb)
    return rgb


def identity_3d(n):
    g = np.linspace(0, 1, n, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([r, gg, b], axis=-1)


def smooth_random_3d(n):
    """A strongly non-linear but smooth LUT with channel cross-talk."""
    t = identity_3d(n)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    return np.stack([
        0.6 * r ** 2 + 0.3 * g * b + 0.1 * np.sin(3 * b),
        0.2 + 0.5 * g ** 0.5 * (1 - 0.3 * r),
        np.clip(1.0 - b + 0.4 * r * g, 0, 2),
    ], axis=-1).astype(np.float32)


# --------------------------------------------------------------------------- rendering


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 1
    sc.cycles.device = "CPU"
    sc.render.compositor_device = DEVICE
    sc.render.use_compositing = True
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.exr_codec = "ZIP"
    return sc


def make_source(rgba):
    h, w = rgba.shape[:2]
    img = bpy.data.images.new("source", w, h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = LIN
    img.alpha_mode = "PREMUL"
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    return img


def render(source_rgba, group=None, strength=None, name="out"):
    """Run source -> [group] -> output through the compositor, return (H, W, 4)."""
    sc = bpy.context.scene
    h, w = source_rgba.shape[:2]
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100

    comp = bpy.data.node_groups.new("Compositor", "CompositorNodeTree")
    comp.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    src = comp.nodes.new("CompositorNodeImage")
    src.image = make_source(source_rgba)
    out = comp.nodes.new("NodeGroupOutput")
    sock = src.outputs["Image"]
    if group is not None:
        gn = comp.nodes.new("CompositorNodeGroup")
        gn.node_tree = group
        if strength is not None:
            gn.inputs["Strength"].default_value = strength
        comp.links.new(sock, gn.inputs["Image"])
        sock = gn.outputs["Image"]
    comp.links.new(sock, out.inputs[0])
    sc.compositing_node_group = comp

    sc.render.filepath = os.path.join(TMP, name + ".exr")
    bpy.ops.render.render(write_still=True)
    res = bpy.data.images.load(sc.render.filepath, check_existing=False)
    res.colorspace_settings.name = "Non-Color"
    px = np.empty(w * h * 4, dtype=np.float32)
    res.pixels.foreach_get(px)
    bpy.data.images.remove(res)
    return px.reshape(h, w, 4)


def test_pixels(w=48, h=24):
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = RNG.random((h, w, 3))
    # Exact grid points and the ends of the range.
    rgba[0, :8, :3] = [[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0],
                       [0, 0, 1], [0.5, 0.5, 0.5], [0.25, 0.75, 1], [1, 1, 0]]
    return rgba


def write(name, text):
    path = os.path.join(TMP, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def cube_text(lut3d=None, lut1d=None, extra=""):
    lines = ['TITLE "test"', extra]
    if lut1d is not None:
        lines.append("LUT_1D_SIZE %d" % len(lut1d))
    if lut3d is not None:
        lines.append("LUT_3D_SIZE %d" % lut3d.shape[0])
    if lut1d is not None:
        lines += ["%.9f %.9f %.9f" % tuple(v) for v in lut1d]
    if lut3d is not None:
        lines += ["%.9f %.9f %.9f" % tuple(v) for v in lut3d.reshape(-1, 3)]
    return "\n".join(lines) + "\n"


def check(name, got, want, tol):
    err = np.abs(got - want).max()
    assert err <= tol, "%s: max error %.3g > %.3g" % (name, err, tol)
    return err


# --------------------------------------------------------------------------- tests


def t_parse_cube():
    p = parsers.parse_cube(write("a.cube", cube_text(smooth_random_3d(5))))
    assert p.lut3d.shape == (5, 5, 5, 3) and p.lut1d is None
    assert np.allclose(p.lut3d, smooth_random_3d(5), atol=1e-6)

    p = parsers.parse_cube(write("b.cube", "# c\nLUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n1 1 1\n"))
    assert p.lut1d.shape == (2, 3) and np.allclose(p.lut1d_max, 2)

    p = parsers.parse_cube(write("c.cube", cube_text(identity_3d(3), np.zeros((4, 3)),
                                                     "LUT_1D_INPUT_RANGE 0 4\nLUT_3D_INPUT_RANGE -1 1")))
    assert p.lut1d.shape == (4, 3) and np.allclose(p.lut1d_max, 4)
    assert np.allclose(p.lut3d_min, -1)

    for bad in ("LUT_3D_SIZE 2\n0 0 0\n", "0 0 0\n", "LUT_1D_SIZE 2\n0 0\n1 1 1\n"):
        try:
            parsers.parse_cube(write("bad.cube", bad))
        except parsers.LUTParseError:
            continue
        raise AssertionError("bad file accepted: %r" % bad)


def t_identity_3d():
    reset()
    lut = parsers.LUT(lut3d=identity_3d(17))
    src = test_pixels()
    out = render(src, builder.build_node_group(lut, "id", LIN, LIN))
    return check("identity 3D", out, src, 2e-5)


def t_nonlinear_3d():
    reset()
    lut = parsers.LUT(lut3d=smooth_random_3d(9))
    src = test_pixels()
    out = render(src, builder.build_node_group(lut, "nl", LIN, LIN))
    return check("non-linear 3D", out[..., :3], ref_apply(lut, src[..., :3]), 2e-5)


def t_1d():
    reset()
    x = np.linspace(0, 1, 33, dtype=np.float32)
    lut = parsers.LUT(lut1d=np.stack([x ** 2.2, x ** 0.5, 1 - x], axis=-1))
    src = test_pixels()
    out = render(src, builder.build_node_group(lut, "1d", LIN, LIN))
    return check("1D", out[..., :3], ref_apply(lut, src[..., :3]), 2e-5)


def t_shaper_and_domain():
    reset()
    x = np.linspace(0, 1, 16, dtype=np.float32)
    path = write("s.cube", cube_text(smooth_random_3d(7), np.stack([x ** 0.6] * 3, -1),
                                     "LUT_1D_INPUT_RANGE 0 2\nLUT_3D_INPUT_RANGE 0 1"))
    lut = parsers.parse_cube(path)
    src = test_pixels()
    src[..., :3] *= 2.4  # goes past the 0-2 shaper range on purpose
    out = render(src, builder.build_node_group(lut, "sh", LIN, LIN))
    return check("shaper + 3D", out[..., :3], ref_apply(lut, src[..., :3]), 2e-5)


def t_domain_3d():
    reset()
    path = write("d.cube", cube_text(smooth_random_3d(5), extra="DOMAIN_MIN -0.5 0 0\nDOMAIN_MAX 1.5 2 1"))
    lut = parsers.parse_cube(path)
    src = test_pixels()
    src[..., :3] = src[..., :3] * 2.2 - 0.6
    out = render(src, builder.build_node_group(lut, "dom", LIN, LIN))
    return check("3D domain", out[..., :3], ref_apply(lut, src[..., :3]), 2e-5)


def t_strength():
    reset()
    lut = parsers.LUT(lut3d=smooth_random_3d(9))
    group = builder.build_node_group(lut, "str", LIN, LIN)
    src = test_pixels()
    full = ref_apply(lut, src[..., :3])
    e0 = check("strength 0", render(src, group, 0.0, "s0")[..., :3], src[..., :3], 2e-5)
    e1 = check("strength 0.3", render(src, group, 0.3, "s3")[..., :3],
               0.7 * src[..., :3] + 0.3 * full, 2e-5)
    return max(e0, e1)


def t_color_spaces():
    """Identity LUT with sRGB in and out must give the input back."""
    reset()
    lut = parsers.LUT(lut3d=identity_3d(33))
    src = test_pixels()
    out = render(src, builder.build_node_group(lut, "srgb", "sRGB", "sRGB"))
    return check("sRGB round trip", out, src, 5e-5)


def t_alpha():
    """Partly transparent pixels: the LUT is applied to the straight colour."""
    reset()
    lut = parsers.LUT(lut3d=smooth_random_3d(9))
    src = test_pixels()
    src[..., 3] = RNG.uniform(0.2, 1.0, src.shape[:2])
    src[..., :3] *= src[..., 3:]  # premultiplied
    out = render(src, builder.build_node_group(lut, "a", LIN, LIN))
    want = ref_apply(lut, src[..., :3] / src[..., 3:]) * src[..., 3:]
    check("alpha channel", out[..., 3], src[..., 3], 1e-6)
    return check("premultiplied colour", out[..., :3], want, 3e-5)


def t_hald():
    reset()
    level, n = 4, 16
    table = smooth_random_3d(n)
    side = level ** 3
    rows = table.reshape(side, side, 3)  # reading order, top row first
    img = bpy.data.images.new("hald", side, side, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"  # write the values as they are
    rgba = np.ones((side, side, 4), np.float32)
    rgba[..., :3] = rows[::-1]
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(TMP, "hald.exr")
    img.file_format = "OPEN_EXR"
    img.save()
    lut = lut_node.load_lut(img.filepath_raw)
    assert np.allclose(lut.lut3d, table, atol=1e-6), "Hald table read wrong"
    src = test_pixels()
    out = render(src, builder.build_node_group(lut, "hald", LIN, LIN))
    return check("Hald", out[..., :3], ref_apply(lut, src[..., :3]), 2e-5)


def t_hald_png():
    """Hald CLUTs are usually 8-bit PNGs written in display (sRGB) values."""
    reset()
    level, n = 4, 16
    side = level ** 3
    table = identity_3d(n)
    rows = table.reshape(side, side, 3)
    img = bpy.data.images.new("haldpng", side, side, alpha=False)
    img.colorspace_settings.name = "sRGB"  # how a PNG from another app is tagged
    rgba = np.ones((side, side, 4), np.float32)
    rgba[..., :3] = rows[::-1]
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(TMP, "hald.png")
    img.file_format = "PNG"
    img.save()
    lut = lut_node.load_lut(img.filepath_raw)
    # The stored bytes must come back unchanged, with no sRGB decoding.
    return check("Hald PNG values", lut.lut3d, np.round(table * 255) / 255, 1e-6)


def t_examples():
    reset()
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    src = test_pixels()
    out = render(src, builder.build_node_group(parsers.parse_cube(os.path.join(folder, "invert.cube")), "inv", LIN, LIN))
    e1 = check("examples/invert.cube", out[..., :3], 1 - src[..., :3], 2e-6)
    out = render(src, builder.build_node_group(parsers.parse_cube(os.path.join(folder, "identity.cube")), "id2", LIN, LIN))
    return max(e1, check("examples/identity.cube", out, src, 2e-6))


def t_save_reload():
    """The group must survive save and reload with no add-on and no LUT file."""
    reset()
    lut = parsers.LUT(lut1d=np.stack([np.linspace(0, 1, 9) ** 1.8] * 3, -1).astype(np.float32),
                      lut3d=smooth_random_3d(9))
    group = builder.build_node_group(lut, "saved", LIN, LIN)
    group.use_fake_user = True
    blend = os.path.join(TMP, "saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend)
    group = bpy.data.node_groups["saved"]
    for img in bpy.data.images:
        assert img.packed_file is not None, "%s is not packed" % img.name
    src = test_pixels()
    out = render(src, group)
    return check("after reload", out[..., :3], ref_apply(lut, src[..., :3]), 2e-5)


def t_export_round_trip():
    """Import -> export at the same size gives the same table back."""
    reset()
    table = smooth_random_3d(17)
    group = builder.build_node_group(parsers.LUT(lut3d=table), "rt", LIN, LIN)
    counts = (len(bpy.data.scenes), len(bpy.data.images), len(bpy.data.node_groups))
    baked = export.bake_group(group, 17, LIN, LIN)
    assert counts == (len(bpy.data.scenes), len(bpy.data.images), len(bpy.data.node_groups)), \
        "bake left temporary data behind"
    # Float32 rounding in the UV maths; well below 16-bit precision (1.5e-5).
    e1 = check("bake", baked, table, 1e-5)
    path = os.path.join(TMP, "rt.cube")
    export.write_cube(path, baked, "rt")
    e2 = check("write + parse", parsers.parse_cube(path).lut3d, baked, 1e-6)
    return max(e1, e2)


def t_export_color_spaces():
    """A LUT imported with sRGB in/out exports to the same file values."""
    reset()
    table = smooth_random_3d(9)
    group = builder.build_node_group(parsers.LUT(lut3d=table), "rts", "sRGB", "sRGB")
    return check("sRGB bake", export.bake_group(group, 9, "sRGB", "sRGB"), table, 1e-4)


def t_export_user_grade():
    """A group made from ordinary grading nodes bakes to the expected LUT."""
    reset()
    group = bpy.data.node_groups.new("grade", "CompositorNodeTree")
    group.interface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor")
    group.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    gin = group.nodes.new("NodeGroupInput")
    exp = group.nodes.new("CompositorNodeExposure")
    exp.inputs["Exposure"].default_value = 1.0  # doubles every value
    inv = group.nodes.new("CompositorNodeInvert")
    gout = group.nodes.new("NodeGroupOutput")
    group.links.new(gin.outputs[0], exp.inputs["Image"])
    group.links.new(exp.outputs[0], inv.inputs["Color"])
    group.links.new(inv.outputs[0], gout.inputs[0])
    _, grid = export.lattice(9)
    return check("Exposure + Invert", export.bake_group(group, 9, LIN, LIN), 1 - 2 * grid, 2e-6)


def t_export_strength():
    reset()
    table = smooth_random_3d(9)
    group = builder.build_node_group(parsers.LUT(lut3d=table), "st", LIN, LIN)
    _, grid = export.lattice(9)
    baked = export.bake_group(group, 9, LIN, LIN, {"Strength": 0.25})
    return check("Strength 0.25", baked, 0.75 * grid + 0.25 * table, 2e-6)


def t_register():
    lut_node.register()
    try:
        assert hasattr(bpy.ops.node, "lut_import")
        reset()
        path = write("op.cube", cube_text(smooth_random_3d(5)))
        assert bpy.ops.node.lut_import(filepath=path, input_space="sRGB", output_space="sRGB") == {"FINISHED"}
        group = bpy.data.node_groups["LUT op"]
        assert builder.is_lut_group(group)
        assert group.nodes[builder.INPUT_SPACE_NODE].to_color_space == "sRGB"
        assert hasattr(bpy.ops.node, "lut_export")
    finally:
        lut_node.unregister()


TESTS = [t_parse_cube, t_identity_3d, t_nonlinear_3d, t_1d, t_shaper_and_domain, t_domain_3d,
         t_strength, t_color_spaces, t_alpha, t_hald, t_hald_png, t_examples, t_save_reload,
         t_export_round_trip, t_export_color_spaces, t_export_user_grade, t_export_strength, t_register]


def main():
    failed = 0
    for t in TESTS:
        try:
            err = t()
            print("PASS %-22s%s" % (t.__name__, "" if err is None else "  max error %.2e" % err))
        except Exception:
            failed += 1
            print("FAIL %s" % t.__name__)
            traceback.print_exc()
    print("\n%d/%d passed (compositor device: %s)" % (len(TESTS) - failed, len(TESTS), DEVICE))
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
