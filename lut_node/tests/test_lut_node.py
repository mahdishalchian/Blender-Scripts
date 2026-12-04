"""Tests for the LUT Node add-on.

Renders through Blender's real compositor and compares against a numpy
reference implementation (reference.py), and, where OpenColorIO is
installed, against OpenColorIO reading the same file. Run with the bpy
module from PyPI:

    pip install bpy==5.3.0 opencolorio
    python lut_node/tests/test_lut_node.py

or inside Blender:

    blender -b --factory-startup --python lut_node/tests/test_lut_node.py

OpenColorIO is optional: without it, the comparisons with it are skipped.
"""

import os
import sys
import tempfile
import traceback

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import lut_node  # noqa: E402
import reference as ref  # noqa: E402
from lut_node import builder, export, parsers  # noqa: E402
from lut_node.parsers import LUT, Stage1D, Stage3D, StageCDL, StageMatrix  # noqa: E402

try:
    import PyOpenColorIO as OCIO
except ImportError:
    OCIO = None

TMP = tempfile.mkdtemp(prefix="lut_node_test_")
LIN = "Linear Rec.709"  # the scene-linear space of Blender's default config
RNG = np.random.default_rng(1)
DEVICE = os.environ.get("LUT_TEST_DEVICE", "CPU")


class Skip(Exception):
    pass


# --------------------------------------------------------------------------- test data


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


def curves_1d(m):
    x = np.linspace(0, 1, m, dtype=np.float32)
    return np.stack([x ** 2.2, x ** 0.5, 1 - x], axis=-1)


def L3(table, **kw):
    return LUT("t", [Stage3D(table, **kw)])


def L1(table, **kw):
    return LUT("t", [Stage1D(table, **kw)])


def test_pixels(w=48, h=24, lo=0.0, hi=1.0):
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = RNG.uniform(lo, hi, (h, w, 3))
    # Exact grid points and the ends of the range.
    rgba[0, :8, :3] = [[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0],
                       [0, 0, 1], [0.5, 0.5, 0.5], [0.25, 0.75, 1], [1, 1, 0]]
    return rgba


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


def render_lut(lut, src, space=LIN):
    return render(src, builder.build_node_group(lut, "lut", space, space))


def write(name, text):
    path = os.path.join(TMP, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def check(name, got, want, tol, rtol=0.0):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    err = np.abs(got - want)
    bad = err > tol + rtol * np.abs(want)
    assert not bad.any(), "%s: max error %.3g (tolerance %.3g + %.3g relative)" % (name, err.max(), tol, rtol)
    return err.max()


def check_lut(name, lut, src, tol=2e-5, rtol=0.0):
    out = render_lut(lut, src)
    return check(name, out[..., :3], ref.apply(lut, src[..., :3]), tol, rtol)


# --------------------------------------------------------------------------- file writers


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


def blue_fastest_rows(table):
    return table.transpose(2, 1, 0, 3).reshape(-1, 3)  # [r, g, b] order, b fastest


def file_3dl(n=17):
    shaper = np.round(np.linspace(0, 1, 17) ** 0.8 * 1023).astype(int)
    rows = np.round(np.clip(blue_fastest_rows(smooth_random_3d(n)), 0, 1) * 4095).astype(int)
    text = "# test\n3DMESH\nMesh 4 12\n" + " ".join(map(str, shaper)) + "\n"
    text += "\n".join("%d %d %d" % tuple(r) for r in rows) + "\nLUT8\ngamma 1.0\n"
    return write("t.3dl", text)


def file_spi1d():
    t = curves_1d(1024)
    return write("t.spi1d", "Version 1\nFrom -0.5 2.0\nLength 1024\nComponents 3\n{\n"
                 + "\n".join("%.8f %.8f %.8f" % tuple(v) for v in t) + "\n}\n")


def file_spi3d(n=9):
    t = smooth_random_3d(n)
    lines = ["SPILUT 1.0", "3 3", "%d %d %d" % (n, n, n)]
    for r in range(n):
        for g in range(n):
            for b in range(n):
                lines.append("%d %d %d %.8f %.8f %.8f" % ((r, g, b) + tuple(t[b, g, r])))
    return write("t.spi3d", "\n".join(lines) + "\n")


def file_spimtx():
    return write("t.spimtx", "0.9 0.2 -0.1 655.35\n0.05 1.1 -0.15 0\n-0.02 0.1 0.92 3276.75\n")


def file_csp(n=9):
    xs = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]
    ys = [0.0, 0.2, 0.45, 0.7, 0.9, 1.0]
    pre = "\n".join("%d\n%s\n%s" % (len(xs), " ".join(map(str, xs)), " ".join(map(str, ys))) for _ in range(3))
    rows = "\n".join("%.8f %.8f %.8f" % tuple(v) for v in smooth_random_3d(n).reshape(-1, 3))
    return write("t.csp", "CSPLUTV100\n3D\n\nBEGIN METADATA\ntest\nEND METADATA\n\n%s\n\n%d %d %d\n%s\n"
                 % (pre, n, n, n, rows))


def file_houdini(n=9, m=64):
    pre = " ".join("%.8f" % v for v in np.linspace(0, 1, m) ** 0.7)
    rows = "\n".join("\t%.8f %.8f %.8f" % tuple(v) for v in smooth_random_3d(n).reshape(-1, 3))
    return write("t.lut", "Version\t\t3\nFormat\t\tany\nType\t\t3D+1D\nFrom\t\t0.0 1.5\nTo\t\t0.0 1.0\n"
                 "Black\t\t0\nWhite\t\t1\nLength\t\t%d %d\nLUT:\nPre {\n%s\n}\n3D {\n%s\n}\n" % (n, m, pre, rows))


def file_discreet():
    x = np.linspace(0, 1, 1024)
    tables = [np.round(x ** p * 4095).astype(int) for p in (0.45, 0.6, 1.4)]
    return write("discreet.lut", "# discreet\nLUT: 3 1024 4096\n\n" + "\n".join(str(v) for t in tables for v in t) + "\n")


def file_discreet_half():
    """65536 entries indexed by half-float code: a log curve from scene linear, 16-bit out."""
    codes = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    codes = np.nan_to_num(codes, nan=0, posinf=65504, neginf=-65504)
    v = np.clip((np.log2(np.maximum(codes, 2 ** -16)) + 16) / 32, 0, 1)
    v = np.where(codes < 0, 0, v)
    return write("film_16fpto16.lut", "LUT: 1 65536\n" + "\n".join(str(int(round(x * 65535))) for x in v) + "\n")


def file_vf(n=9):
    m = np.array([[0.9, 0.05, 0.0, 0.02], [0.0, 1.0, 0.1, 0.0], [0.05, 0.0, 0.85, 0.01], [0, 0, 0, 1]])
    m[:, :3] /= n  # Nuke stores the matrix divided by the grid size
    rows = blue_fastest_rows(smooth_random_3d(n))
    return write("t.vf", "#Inventor V2.1 ascii\ngrid_size %d %d %d\nglobal_transform %s\ndata\n%s\n"
                 % (n, n, n, " ".join("%.9f" % v for v in m.ravel()),
                    "\n".join("%.8f %.8f %.8f" % tuple(v) for v in rows)))


def file_cc():
    return write("t.cc", '<ColorCorrection id="look"><SOPNode><Slope>1.1 0.95 0.9</Slope>'
                 "<Offset>0.02 -0.01 0.03</Offset><Power>1.2 0.9 1.05</Power></SOPNode>"
                 "<SatNode><Saturation>0.8</Saturation></SatNode></ColorCorrection>")


def file_ccc():
    return write("t.ccc", '<ColorCorrectionCollection xmlns="urn:ASC:CDL:v1.01">'
                 '<ColorCorrection id="a"><SOPNode><Slope>1.2 1 1</Slope><Offset>0 0 0</Offset>'
                 "<Power>1 1 1</Power></SOPNode></ColorCorrection>"
                 '<ColorCorrection id="b"><SatNode><Saturation>0</Saturation></SatNode></ColorCorrection>'
                 "</ColorCorrectionCollection>")


# --------------------------------------------------------------------------- core tests


def t_parse_cube():
    (p,) = parsers.parse_cube(write("a.cube", cube_text(smooth_random_3d(5))))
    assert [type(s) for s in p.stages] == [Stage3D]
    assert np.allclose(p.stages[0].table, smooth_random_3d(5), atol=1e-6)

    (p,) = parsers.parse_cube(write("b.cube", "# c\nLUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n1 1 1\n"))
    assert p.stages[0].table.shape == (2, 3) and np.allclose(p.stages[0].hi, 2)

    (p,) = parsers.parse_cube(write("c.cube", cube_text(identity_3d(3), np.zeros((4, 3)),
                                                        "LUT_1D_INPUT_RANGE 0 4\nLUT_3D_INPUT_RANGE -1 1")))
    assert [type(s) for s in p.stages] == [Stage1D, Stage3D]
    assert np.allclose(p.stages[0].hi, 4) and np.allclose(p.stages[1].lo, -1)

    for bad in ("LUT_3D_SIZE 2\n0 0 0\n", "0 0 0\n", "LUT_1D_SIZE 2\n0 0\n1 1 1\n"):
        try:
            parsers.parse_cube(write("bad.cube", bad))
        except parsers.LUTParseError:
            continue
        raise AssertionError("bad file accepted: %r" % bad)


def t_identity_3d():
    reset()
    src = test_pixels()
    return check("identity 3D", render_lut(L3(identity_3d(17)), src), src, 2e-5)


def t_nonlinear_3d():
    reset()
    return check_lut("non-linear 3D", L3(smooth_random_3d(9)), test_pixels())


def t_large_3d():
    """65³ uses a 9×9 grid of slices (585×585 image) instead of a 4225-wide strip."""
    reset()
    return check_lut("65³ grid", L3(smooth_random_3d(65)), test_pixels())


def t_1d():
    reset()
    return check_lut("1D", L1(curves_1d(33)), test_pixels())


def t_1d_long():
    """10000 samples are stored in rows of 4096 that share their end samples."""
    reset()
    return check_lut("1D, 10000 samples", L1(curves_1d(10000)), test_pixels(), 3e-5)


def t_half_domain():
    reset()
    codes = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    codes = np.nan_to_num(codes, nan=0, posinf=65504, neginf=-65504)
    table = np.stack([np.cbrt(codes), np.tanh(codes), codes * 0.5], -1).astype(np.float32)
    src = test_pixels()
    src[..., :3] = np.sign(RNG.uniform(-0.3, 1, src[..., :3].shape)) * np.exp(RNG.uniform(-20, 11, src[..., :3].shape))
    src[0, :4, :3] = [[0, 0, 0], [6.1e-5, 1, 2], [-1, 65504, 1e6], [0.5, 2 ** -24, 3]]
    return check_lut("half-float domain 1D", L1(table, half_domain=True), src, 2e-5, 2e-5)


def t_shaper_and_domain():
    reset()
    path = write("s.cube", cube_text(smooth_random_3d(7), np.stack([np.linspace(0, 1, 16) ** 0.6] * 3, -1),
                                     "LUT_1D_INPUT_RANGE 0 2\nLUT_3D_INPUT_RANGE 0 1"))
    (lut,) = parsers.parse_cube(path)
    return check_lut("shaper + 3D", lut, test_pixels(hi=2.4))


def t_domain_3d():
    reset()
    (lut,) = parsers.parse_cube(write("d.cube", cube_text(smooth_random_3d(5),
                                                          extra="DOMAIN_MIN -0.5 0 0\nDOMAIN_MAX 1.5 2 1")))
    return check_lut("3D domain", lut, test_pixels(lo=-0.6, hi=1.6))


def t_matrix():
    reset()
    m = np.array([[0.9, 0.2, -0.1, 0.01], [0.05, 1.1, -0.15, 0], [-0.02, 0.1, 0.92, 0.05]], np.float32)
    return check_lut("matrix", LUT("m", [StageMatrix(m)]), test_pixels(lo=-0.5, hi=3))


def t_cdl():
    reset()
    src = test_pixels(lo=-0.3, hi=1.5)
    errs = []
    for clamp in (False, True):
        cdl = StageCDL(np.array([1.1, 0.95, 0.9]), np.array([0.02, -0.01, 0.03]),
                       np.array([1.2, 0.9, 1.0]), 0.8, clamp)
        errs.append(check_lut("CDL clamp=%s" % clamp, LUT("c", [cdl]), src))
    return max(errs)


def t_strength():
    reset()
    lut = L3(smooth_random_3d(9))
    group = builder.build_node_group(lut, "str", LIN, LIN)
    src = test_pixels()
    full = ref.apply(lut, src[..., :3])
    e0 = check("strength 0", render(src, group, 0.0, "s0")[..., :3], src[..., :3], 2e-5)
    e1 = check("strength 0.3", render(src, group, 0.3, "s3")[..., :3], 0.7 * src[..., :3] + 0.3 * full, 2e-5)
    return max(e0, e1)


def t_color_spaces():
    """Identity LUT with sRGB in and out must give the input back."""
    reset()
    src = test_pixels()
    return check("sRGB round trip", render_lut(L3(identity_3d(33)), src, "sRGB"), src, 5e-5)


def t_alpha():
    """Partly transparent pixels: the LUT is applied to the straight colour."""
    reset()
    lut = L3(smooth_random_3d(9))
    src = test_pixels()
    src[..., 3] = RNG.uniform(0.2, 1.0, src.shape[:2])
    src[..., :3] *= src[..., 3:]  # premultiplied
    out = render_lut(lut, src)
    want = ref.apply(lut, src[..., :3] / src[..., 3:]) * src[..., 3:]
    check("alpha channel", out[..., 3], src[..., 3], 1e-6)
    return check("premultiplied colour", out[..., :3], want, 3e-5)


def t_examples():
    reset()
    folder = os.path.join(os.path.dirname(HERE), "examples")
    src = test_pixels()
    (inv,) = parsers.parse_cube(os.path.join(folder, "invert.cube"))
    e1 = check("examples/invert.cube", render_lut(inv, src)[..., :3], 1 - src[..., :3], 2e-6)
    (idt,) = parsers.parse_cube(os.path.join(folder, "identity.cube"))
    return max(e1, check("examples/identity.cube", render_lut(idt, src), src, 2e-6))


def t_save_reload():
    """The group must survive save and reload with no add-on and no LUT file."""
    reset()
    lut = LUT("s", [Stage1D(curves_1d(9)), Stage3D(smooth_random_3d(9)),
                    StageCDL(saturation=1.3), StageMatrix(np.eye(3, 4, dtype=np.float32) * 0.9)])
    group = builder.build_node_group(lut, "saved", LIN, LIN)
    group.use_fake_user = True
    blend = os.path.join(TMP, "saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend)
    group = bpy.data.node_groups["saved"]
    for img in bpy.data.images:
        assert img.packed_file is not None, "%s is not packed" % img.name
    src = test_pixels()
    return check("after reload", render(src, group)[..., :3], ref.apply(lut, src[..., :3]), 2e-5)


# --------------------------------------------------------------------------- LUT images


def save_image(name, rows_top_down, fmt="OPEN_EXR"):
    h, w = rows_top_down.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=fmt == "OPEN_EXR")
    img.colorspace_settings.name = "Non-Color"  # write the values as they are
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = rows_top_down[::-1]
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(TMP, name + (".exr" if fmt == "OPEN_EXR" else ".png"))
    img.file_format = fmt
    img.save()
    return img.filepath_raw


def t_image_layouts():
    """Hald, horizontal / vertical strips (both orientations) and GPUImage tiles."""
    reset()
    errs = []
    t16 = smooth_random_3d(16)  # 16 = 4² entries per axis: Hald level 4, 4×4 tiles
    hald = t16.reshape(64, 64, 3)
    strip = t16.transpose(1, 0, 2, 3).reshape(16, 256, 3)         # [g, b*16 + r]
    tiles = t16.reshape(4, 4, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(64, 64, 3)
    cases = [("hald", hald), ("strip", strip), ("strip_flipped", strip[::-1]),
             ("vstrip", t16.reshape(256, 16, 3)), ("tiles", tiles), ("tiles_flipped", tiles[::-1])]
    for name, rows in cases:
        (lut,) = lut_node.load_luts(save_image(name, rows))
        errs.append(check("image layout " + name, lut.stages[0].table, t16, 1e-6))
    return max(errs)


def t_hald_png():
    """Hald CLUTs are usually 8-bit PNGs written in display (sRGB) values."""
    reset()
    table = identity_3d(16)
    path = save_image("haldpng", table.reshape(64, 64, 3), "PNG")
    (lut,) = lut_node.load_luts(path)
    # The stored bytes must come back unchanged, with no sRGB decoding.
    return check("Hald PNG values", lut.stages[0].table, np.round(table * 255) / 255, 1e-6)


# --------------------------------------------------------------------------- formats


def t_vlt():
    n = 17
    table = smooth_random_3d(n)
    codes = np.round(np.clip(table, 0, 1) * 4095).astype(int)
    text = '# panasonic vlt file version 1.0\n# source vlt file ""\nLUT_3D_SIZE 17\n\n'
    (lut,) = parsers.parse_text_file(write("t.vlt", text + "\n".join("%d %d %d" % tuple(v) for v in codes.reshape(-1, 3))))
    return check("vlt", lut.stages[0].table, codes / 4095.0, 1e-6)


def t_cdl_collection():
    luts = parsers.parse_text_file(file_ccc())
    assert [l.title for l in luts] == ["a", "b"], [l.title for l in luts]
    assert np.allclose(luts[0].stages[0].slope, [1.2, 1, 1]) and luts[1].stages[0].saturation == 0


FORMAT_FILES = [
    ("3dl", file_3dl), ("spi1d", file_spi1d), ("spi3d", file_spi3d), ("spimtx", file_spimtx),
    ("csp", file_csp), ("houdini", file_houdini), ("discreet", file_discreet),
    ("discreet half", file_discreet_half), ("vf", file_vf), ("cc", file_cc),
]


def t_formats_vs_ocio():
    """Each format end to end: the compositor output against OpenColorIO's for the same file."""
    if OCIO is None:
        raise Skip("PyOpenColorIO is not installed")
    reset()
    cfg = OCIO.Config.CreateRaw()
    worst = 0.0
    for name, make in FORMAT_FILES:
        path = make()
        (lut,) = parsers.parse_text_file(path)
        src = test_pixels(lo=-0.2, hi=1.3)
        if name == "discreet half":
            src[..., :3] = np.exp(RNG.uniform(-14, 8, src[..., :3].shape))
        want = src[..., :3].reshape(-1, 3).astype(np.float32).copy()
        proc = cfg.getProcessor(OCIO.FileTransform(src=path, interpolation=OCIO.INTERP_LINEAR))
        proc.getDefaultCPUProcessor().applyRGB(want)
        got = render_lut(lut, src)[..., :3].reshape(-1, 3)
        worst = max(worst, check("%s vs OpenColorIO" % name, got, want, 5e-5, 5e-5))
    return worst


def t_import_operator():
    """The import operator handles every format, and a CDL collection gives one group each."""
    lut_node.register()
    try:
        assert hasattr(bpy.ops.node, "lut_import") and hasattr(bpy.ops.node, "lut_export")
        reset()
        for _, make in FORMAT_FILES + [("vlt", lambda: write("op.vlt", "LUT_3D_SIZE 2\n" + "0 0 0\n" * 8))]:
            path = make()
            before = len(bpy.data.node_groups)
            assert bpy.ops.node.lut_import(filepath=path, input_space="sRGB", output_space="sRGB") == {"FINISHED"}
            assert len(bpy.data.node_groups) == before + 1, path
        before = set(bpy.data.node_groups)
        bpy.ops.node.lut_import(filepath=file_ccc(), input_space="sRGB", output_space="sRGB", cdl_clamp=True)
        new = sorted(set(bpy.data.node_groups) - before, key=lambda g: g.name)
        assert [g.name for g in new] == ["LUT a", "LUT b"], [g.name for g in new]
        assert all(builder.is_lut_group(g) for g in new)
        assert any("clamped" in n.label for n in new[0].nodes if n.bl_idname == "NodeFrame")
    finally:
        lut_node.unregister()


# --------------------------------------------------------------------------- export


def t_export_round_trip():
    """Import -> export at the same size gives the same table back."""
    reset()
    table = smooth_random_3d(17)
    group = builder.build_node_group(L3(table), "rt", LIN, LIN)
    counts = (len(bpy.data.scenes), len(bpy.data.images), len(bpy.data.node_groups))
    baked = export.bake_group(group, 17, LIN, LIN)
    assert counts == (len(bpy.data.scenes), len(bpy.data.images), len(bpy.data.node_groups)), \
        "bake left temporary data behind"
    # Float32 rounding in the UV maths; well below 16-bit precision (1.5e-5).
    e1 = check("bake", baked, table, 1e-5)
    path = os.path.join(TMP, "rt.cube")
    export.write_cube(path, baked, "rt")
    e2 = check("write + parse", parsers.parse_cube(path)[0].stages[0].table, baked, 1e-6)
    return max(e1, e2)


def t_export_color_spaces():
    """A LUT imported with sRGB in/out exports to the same file values."""
    reset()
    table = smooth_random_3d(9)
    group = builder.build_node_group(L3(table), "rts", "sRGB", "sRGB")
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
    group = builder.build_node_group(L3(table), "st", LIN, LIN)
    _, grid = export.lattice(9)
    baked = export.bake_group(group, 9, LIN, LIN, {"Strength": 0.25})
    return check("Strength 0.25", baked, 0.75 * grid + 0.25 * table, 2e-6)


TESTS = [t_parse_cube, t_identity_3d, t_nonlinear_3d, t_large_3d, t_1d, t_1d_long, t_half_domain,
         t_shaper_and_domain, t_domain_3d, t_matrix, t_cdl, t_strength, t_color_spaces, t_alpha,
         t_examples, t_save_reload, t_image_layouts, t_hald_png, t_vlt, t_cdl_collection,
         t_formats_vs_ocio, t_import_operator,
         t_export_round_trip, t_export_color_spaces, t_export_user_grade, t_export_strength]


def main():
    failed = skipped = 0
    for t in TESTS:
        try:
            err = t()
            print("PASS %-24s%s" % (t.__name__, "" if err is None else "  max error %.2e" % err))
        except Skip as e:
            skipped += 1
            print("SKIP %-24s  %s" % (t.__name__, e))
        except Exception:
            failed += 1
            print("FAIL %s" % t.__name__)
            traceback.print_exc()
    print("\n%d passed, %d failed, %d skipped (compositor device: %s)"
          % (len(TESTS) - failed - skipped, failed, skipped, DEVICE))
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
