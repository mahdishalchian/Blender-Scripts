"""LUT Node: import LUT files as compositor node groups."""

bl_info = {
    "name": "LUT Node",
    "author": "Mahdi Shalchian",
    "version": (0, 1, 0),
    "blender": (5, 3, 0),
    "location": "Compositor > Add > LUT, or Sidebar > LUT",
    "description": "Import LUT files (.cube, Hald CLUT) as compositor node groups",
    "category": "Compositing",
}

import os

import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import builder, parsers

FILE_FILTER = ";".join("*" + e for e in sorted(set(parsers.TEXT_PARSERS) | parsers.HALD_EXTENSIONS))

_colorspace_items = []


def colorspace_items(self, context):
    # Blender requires the returned list to stay alive, so it is cached.
    if not _colorspace_items:
        prop = bpy.types.CompositorNodeConvertColorSpace.bl_rna.properties["from_color_space"]
        _colorspace_items.extend((i.identifier, i.name, i.description) for i in prop.enum_items)
    return _colorspace_items


def _default_space():
    names = [i[0] for i in colorspace_items(None, None)]
    return names.index("sRGB") if "sRGB" in names else 0


def load_lut(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in parsers.TEXT_PARSERS:
        return parsers.parse_text_file(path)
    if ext in parsers.HALD_EXTENSIONS:
        img = bpy.data.images.load(path, check_existing=False)
        try:
            img.colorspace_settings.name = "Non-Color"
            w, h = img.size
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            # Blender stores the bottom row first; Hald is read from the top.
            px = px.reshape(h, w, 4)[::-1]
        finally:
            bpy.data.images.remove(img)
        lut = parsers.hald_from_pixels(px)
        lut.title = os.path.splitext(os.path.basename(path))[0]
        return lut
    raise parsers.LUTParseError("Unsupported LUT format: %s" % ext)


def compositor_tree(context):
    space = context.space_data
    if space and space.type == "NODE_EDITOR" and space.edit_tree \
            and space.edit_tree.bl_idname == "CompositorNodeTree":
        return space.edit_tree
    return None


class NODE_OT_lut_import(bpy.types.Operator, ImportHelper):
    """Import a LUT file as a compositor node group"""

    bl_idname = "node.lut_import"
    bl_label = "Import LUT"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default=FILE_FILTER, options={"HIDDEN"})
    input_space: EnumProperty(
        name="LUT Input",
        description="Colour space the LUT expects its input in",
        items=colorspace_items,
    )
    output_space: EnumProperty(
        name="LUT Output",
        description="Colour space of the LUT's output",
        items=colorspace_items,
    )

    def invoke(self, context, event):
        # Dynamic enums cannot have a static default, so pick sRGB here.
        if not self.properties.is_property_set("input_space"):
            self.input_space = colorspace_items(None, None)[_default_space()][0]
        if not self.properties.is_property_set("output_space"):
            self.output_space = colorspace_items(None, None)[_default_space()][0]
        return ImportHelper.invoke(self, context, event)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "input_space")
        col.prop(self, "output_space")

    def execute(self, context):
        try:
            lut = load_lut(self.filepath)
        except (parsers.LUTParseError, OSError, RuntimeError, ValueError) as e:
            self.report({"ERROR"}, "Could not read LUT: %s" % e)
            return {"CANCELLED"}

        name = "LUT " + os.path.splitext(os.path.basename(self.filepath))[0]
        group = builder.build_node_group(lut, name, self.input_space, self.output_space)
        group["lut_source"] = self.filepath

        tree = compositor_tree(context)
        if tree is None:
            self.report({"INFO"}, "Created node group '%s'" % group.name)
            return {"FINISHED"}

        for n in tree.nodes:
            n.select = False
        node = tree.nodes.new("CompositorNodeGroup")
        node.node_tree = group
        node.label = lut.title or name
        node.location = context.space_data.cursor_location
        node.select = True
        tree.nodes.active = node
        return {"FINISHED"}


class NODE_PT_lut(bpy.types.Panel):
    bl_label = "LUT"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "LUT"

    @classmethod
    def poll(cls, context):
        return compositor_tree(context) is not None

    def draw(self, context):
        layout = self.layout
        layout.operator(NODE_OT_lut_import.bl_idname, icon="IMPORT")

        node = compositor_tree(context).nodes.active
        group = getattr(node, "node_tree", None)
        if not builder.is_lut_group(group):
            return

        box = layout.box()
        box.label(text=node.label or group.name, icon="COLOR")
        strength = node.inputs.get(builder.STRENGTH_SOCKET)
        if strength and not strength.is_linked:
            box.prop(strength, "default_value", text="Strength")
        inp = group.nodes.get(builder.INPUT_SPACE_NODE)
        out = group.nodes.get(builder.OUTPUT_SPACE_NODE)
        if inp:
            box.prop(inp, "to_color_space", text="LUT Input")
        if out:
            box.prop(out, "from_color_space", text="LUT Output")
        if group.get("lut_source"):
            box.label(text=os.path.basename(group["lut_source"]), icon="FILE")


def draw_add_menu(self, context):
    if compositor_tree(context) is not None:
        self.layout.separator()
        self.layout.operator(NODE_OT_lut_import.bl_idname, text="LUT...", icon="COLOR")


classes = (NODE_OT_lut_import, NODE_PT_lut)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.NODE_MT_add.append(draw_add_menu)


def unregister():
    bpy.types.NODE_MT_add.remove(draw_add_menu)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
