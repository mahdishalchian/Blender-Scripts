"""Bake a compositor node group into a .cube file.

A lattice image holding every grid colour of an N×N×N LUT is sent through
the node group in a temporary scene, and the colours that come out are
written as the LUT table. Anything that only depends on each pixel's own
colour is captured exactly at the grid points (Curves, Color Balance,
Hue/Saturation, Exposure, other LUT nodes, ...). Filters that look at
neighbouring pixels or at the pixel's position (Blur, Glare, Vignette,
masks) cannot be stored in a LUT.
"""

import os
import shutil
import tempfile

import bpy
import numpy as np


def lattice(n):
    """Grid colours laid out like the LUT images: (n rows, n*n columns, 3), row = green,
    column = blue*n + red. Row 0 is the bottom row."""
    g = np.linspace(0.0, 1.0, n, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")  # [b, g, r]
    grid = np.stack([r, gg, b], axis=-1)
    return grid.transpose(1, 0, 2, 3).reshape(n, n * n, 3), grid


def _image_from_rgb(name, rgb):
    h, w = rgb.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = rgb
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    return img


def _set_inputs(group_node_inputs, values):
    for name, value in values.items():
        sock = group_node_inputs.get(name)
        if sock is not None and hasattr(sock, "default_value"):
            sock.default_value = value


def unlinked_input_values(node):
    """Current values of a group node's inputs (Strength, etc.), to reproduce them."""
    values = {}
    for sock in node.inputs[1:]:
        if not sock.is_linked and hasattr(sock, "default_value"):
            v = sock.default_value
            values[sock.name] = tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
    return values


def bake_group(group, size=33, input_space="sRGB", output_space="sRGB", input_values=None):
    """Run the lattice through ``group`` and return the table, shape (size,)*3 + (3,), [b, g, r]."""
    if size < 4:
        raise ValueError("LUT size must be at least 4.")
    rows, _ = lattice(size)

    scene = bpy.data.scenes.new("LUT Bake")
    tree = bpy.data.node_groups.new("LUT Bake", "CompositorNodeTree")
    src = _image_from_rgb("LUT Bake Lattice", rows)
    out_dir = tempfile.mkdtemp(prefix="lut_bake_")
    had_render_result = any(i.type == "RENDER_RESULT" for i in bpy.data.images)
    result = None
    try:
        r = scene.render
        try:
            r.engine = "CYCLES"
            scene.cycles.samples = 1
            scene.cycles.device = "CPU"
        except (TypeError, AttributeError):
            pass  # Cycles disabled: the default engine renders an empty scene just as well
        r.resolution_x, r.resolution_y = size * size, size
        r.resolution_percentage = 100
        r.use_compositing = True
        r.use_sequencer = False
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        r.image_settings.exr_codec = "ZIP"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        r.filepath = os.path.join(out_dir, "bake.exr")

        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        nodes, links = tree.nodes, tree.links
        img_node = nodes.new("CompositorNodeImage")
        img_node.image = src

        to_linear = nodes.new("CompositorNodeConvertColorSpace")
        to_linear.from_color_space = input_space
        to_linear.to_color_space = "scene_linear"
        links.new(img_node.outputs["Image"], to_linear.inputs["Image"])

        gnode = nodes.new("CompositorNodeGroup")
        gnode.node_tree = group
        color_in = next((s for s in gnode.inputs if s.type == "RGBA"), None)
        color_out = next((s for s in gnode.outputs if s.type == "RGBA"), None)
        if color_in is None or color_out is None:
            raise ValueError("The node group needs a colour input and a colour output.")
        _set_inputs(gnode.inputs, input_values or {})
        links.new(to_linear.outputs["Image"], color_in)

        from_linear = nodes.new("CompositorNodeConvertColorSpace")
        from_linear.from_color_space = "scene_linear"
        from_linear.to_color_space = output_space
        links.new(color_out, from_linear.inputs["Image"])

        gout = nodes.new("NodeGroupOutput")
        links.new(from_linear.outputs["Image"], gout.inputs[0])
        scene.compositing_node_group = tree

        bpy.ops.render.render(write_still=True, scene=scene.name)

        result = bpy.data.images.load(r.filepath, check_existing=False)
        result.colorspace_settings.name = "Non-Color"
        w, h = result.size
        if (w, h) != (size * size, size):
            raise RuntimeError("Unexpected bake size %dx%d." % (w, h))
        px = np.empty(w * h * 4, dtype=np.float32)
        result.pixels.foreach_get(px)
    finally:
        if result is not None:
            bpy.data.images.remove(result)
        bpy.data.images.remove(src)
        bpy.data.scenes.remove(scene)
        bpy.data.node_groups.remove(tree)
        if not had_render_result:
            for img in [i for i in bpy.data.images if i.type == "RENDER_RESULT"]:
                bpy.data.images.remove(img)
        shutil.rmtree(out_dir, ignore_errors=True)

    rgb = px.reshape(size, size * size, 4)[..., :3]  # [g, b*n + r]
    return rgb.reshape(size, size, size, 3).transpose(1, 0, 2, 3)  # [b, g, r]


def write_cube(path, table, title=""):
    n = table.shape[0]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Created with Blender LUT Node\n")
        if title:
            f.write('TITLE "%s"\n' % title.replace('"', "'"))
        f.write("LUT_3D_SIZE %d\n" % n)
        f.write("DOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\n")
        np.savetxt(f, table.reshape(-1, 3), fmt="%.6f")
