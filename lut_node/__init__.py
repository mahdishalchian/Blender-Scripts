"""LUT Node: import LUT files as compositor node groups, and bake node groups to .cube."""

bl_info = {
    "name": "LUT Node",
    "author": "Mahdi Shalchian",
    "version": (0, 3, 0),
    "blender": (5, 3, 0),
    "location": "Compositor > Add > LUT, or Sidebar > LUT",
    "description": "Import LUT files (.cube, .3dl, .csp, .spi1d/.spi3d, CDL, ...) as compositor node groups and export .cube",
    "category": "Compositing",
}

import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import builder, export, parsers

FILE_FILTER = ";".join("*" + e for e in sorted(set(parsers.TEXT_PARSERS) | parsers.IMAGE_EXTENSIONS))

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


def load_luts(path):
    """Read a LUT file. Returns a list: a CDL collection can hold several corrections."""
    ext = os.path.splitext(path)[1].lower()
    if ext in parsers.TEXT_PARSERS:
        return parsers.parse_text_file(path)
    if ext in parsers.IMAGE_EXTENSIONS:
        img = bpy.data.images.load(path, check_existing=False)
        try:
            img.colorspace_settings.name = "Non-Color"
            w, h = img.size
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            # Blender stores the bottom row first; LUT images are read from the top.
            px = px.reshape(h, w, 4)[::-1]
        finally:
            bpy.data.images.remove(img)
        return [parsers.lut_from_image_pixels(px, os.path.splitext(os.path.basename(path))[0])]
    raise parsers.LUTParseError("Unsupported LUT format: %s" % ext)


def load_lut(path):
    """The first LUT in a file (kept for scripts written against version 0.2)."""
    return load_luts(path)[0]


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
    cdl_clamp: BoolProperty(
        name="Clamp CDL to 0-1",
        description="ASC CDL files only. On: clamp as the ASC v1.2 spec says (for display-referred "
                    "images). Off: leave values outside 0-1 alone, as OpenColorIO does (keeps highlights)",
        default=False,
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
        if os.path.splitext(self.filepath)[1].lower() in (".cc", ".ccc", ".cdl"):
            col.prop(self, "cdl_clamp")

    def execute(self, context):
        try:
            luts = load_luts(self.filepath)
        except (parsers.LUTParseError, OSError, RuntimeError, ValueError) as e:
            self.report({"ERROR"}, "Could not read LUT: %s" % e)
            return {"CANCELLED"}

        base = os.path.splitext(os.path.basename(self.filepath))[0]
        groups = []
        for lut in luts:
            for stage in lut.stages:
                if isinstance(stage, parsers.StageCDL):
                    stage.clamp = self.cdl_clamp
            name = "LUT " + (lut.title if len(luts) > 1 else base)
            group = builder.build_node_group(lut, name, self.input_space, self.output_space)
            group["lut_source"] = self.filepath
            groups.append((lut, group))

        tree = compositor_tree(context)
        if tree is None:
            self.report({"INFO"}, "Created %s" % ", ".join("'%s'" % g.name for _, g in groups))
            return {"FINISHED"}

        for n in tree.nodes:
            n.select = False
        x, y = context.space_data.cursor_location
        for i, (lut, group) in enumerate(groups):
            node = tree.nodes.new("CompositorNodeGroup")
            node.node_tree = group
            node.label = lut.title or group.name
            node.location = (x, y - 160 * i)
            node.select = True
            tree.nodes.active = node
        if len(groups) > 1:
            self.report({"INFO"}, "The file holds %d corrections; added one node each" % len(groups))
        return {"FINISHED"}


def active_group_node(context):
    tree = compositor_tree(context)
    node = tree.nodes.active if tree else None
    if node is not None and node.select and getattr(node, "node_tree", None) is not None:
        return node
    return None


class NODE_OT_lut_export(bpy.types.Operator, ExportHelper):
    """Bake the selected node group into a .cube LUT file"""

    bl_idname = "node.lut_export"
    bl_label = "Export as .cube"

    filename_ext = ".cube"
    filter_glob: StringProperty(default="*.cube", options={"HIDDEN"})
    size: IntProperty(
        name="LUT Size",
        description="Grid points per axis: 33 is the usual choice, 65 is finer and larger",
        default=33, min=4, max=129,
    )
    input_space: EnumProperty(
        name="LUT Input",
        description="Colour space the exported LUT expects its input in",
        items=colorspace_items,
    )
    output_space: EnumProperty(
        name="LUT Output",
        description="Colour space the exported LUT produces",
        items=colorspace_items,
    )

    @classmethod
    def poll(cls, context):
        return active_group_node(context) is not None

    def invoke(self, context, event):
        node = active_group_node(context)
        group = node.node_tree
        # A LUT group exports in the spaces it was imported with, so the file round-trips.
        inp = group.nodes.get(builder.INPUT_SPACE_NODE) if builder.is_lut_group(group) else None
        out = group.nodes.get(builder.OUTPUT_SPACE_NODE) if builder.is_lut_group(group) else None
        default = colorspace_items(None, None)[_default_space()][0]
        if not self.properties.is_property_set("input_space"):
            self.input_space = inp.to_color_space if inp else default
        if not self.properties.is_property_set("output_space"):
            self.output_space = out.from_color_space if out else default
        if not self.filepath:
            name = bpy.path.clean_name(node.label or group.name)
            folder = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ""
            self.filepath = os.path.join(folder, name + self.filename_ext)
        return ExportHelper.invoke(self, context, event)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "size")
        col.prop(self, "input_space")
        col.prop(self, "output_space")

    def execute(self, context):
        node = active_group_node(context)
        if node is None:
            self.report({"ERROR"}, "Select a node group to export")
            return {"CANCELLED"}
        linked = [s.name for s in node.inputs[1:] if s.is_linked]
        if linked:
            self.report({"WARNING"}, "Linked inputs are baked at their default values: " + ", ".join(linked))
        try:
            table = export.bake_group(node.node_tree, self.size, self.input_space, self.output_space,
                                      export.unlinked_input_values(node))
            export.write_cube(self.filepath, table, node.label or node.node_tree.name)
        except (ValueError, RuntimeError, OSError) as e:
            self.report({"ERROR"}, "Could not export LUT: %s" % e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Saved %s" % os.path.basename(self.filepath))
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
        row = layout.row(align=True)
        row.operator(NODE_OT_lut_import.bl_idname, text="Import", icon="IMPORT")
        row.operator(NODE_OT_lut_export.bl_idname, text="Export", icon="EXPORT")

        node = active_group_node(context)
        if node is None:
            col = layout.column(align=True)
            col.label(text="To export, select a node group.", icon="INFO")
            col.label(text="Ctrl+G groups the selected nodes.")
            return
        group = node.node_tree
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


classes = (NODE_OT_lut_import, NODE_OT_lut_export, NODE_PT_lut)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.NODE_MT_add.append(draw_add_menu)


def unregister():
    bpy.types.NODE_MT_add.remove(draw_add_menu)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
