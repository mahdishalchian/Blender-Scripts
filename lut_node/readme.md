# LUT Node

A Blender 5.3 add-on that imports LUT files as **compositor node groups**, and
exports any colour-grading node group as a `.cube` LUT.

The LUT is applied by ordinary compositor nodes, and its table is stored in an
image packed into the `.blend` file. A file that uses the node renders the same
on a computer without this add-on.

## Supported formats

| Format | From | Notes |
|---|---|---|
| `.cube` | Adobe, DaVinci Resolve, Iridas | 1D, 3D, 1D shaper + 3D; `DOMAIN_MIN/MAX`, `LUT_1D/3D_INPUT_RANGE` |
| `.3dl` | Autodesk Flame, Lustre | Integer codes, bit depth detected; shaper line |
| `.csp` | Cinespace | 1D or 3D, with non-uniform prelut (spline) |
| `.spi1d`, `.spi3d`, `.spimtx` | Sony Imageworks / OpenColorIO | |
| `.lut` | Houdini | 1D (`C`), 3D, 3D+1D |
| `.lut`, `.1dl` | Autodesk Discreet 1D | 8 to 16-bit and 16-bit float; 65536-entry tables use a half-float input domain |
| `.vf` | Nuke | 3D with its global transform matrix |
| `.vlt` | Panasonic VariCam / Lumix (V-Log) | 12-bit 3D |
| `.cc`, `.ccc`, `.cdl` | ASC CDL | A file with several corrections gives one node each; optional 0-1 clamp |
| LUT images (`.png`, `.tif`, `.exr`, …) | | Hald CLUT, strips (N²×N or N×N², e.g. Unreal/Unity), square tile grids (GPUImage `lookup.png`); layout and orientation are detected |

All the formats OpenColorIO also reads are tested against it: the compositor's
output matches OpenColorIO's for the same file.

The `.vlt` reader follows Panasonic's published description (12-bit codes, red
varying fastest) but could not be checked against an official sample file.

## Install

1. Zip the contents of this folder (`__init__.py`, `builder.py`, `export.py`,
   `parsers.py`, `blender_manifest.toml`).
2. In Blender: **Edit > Preferences > Get Extensions > ⌄ > Install from Disk**, pick the zip.

## Use

In the Compositor: **Add > LUT...**, or the **LUT** tab in the sidebar (N).

Pick the file and two colour spaces:

- **LUT Input**: the colour space the LUT expects. Most creative LUTs expect
  Rec.709 / sRGB. Camera LUTs expect a log space (ARRI LogC, S-Log3, V-Log, …).
- **LUT Output**: the colour space the LUT produces, usually sRGB.

The node has a **Strength** input (0 = off, 1 = full LUT). With the node selected,
the sidebar shows Strength and both colour spaces, which can be changed at any time.

### Getting the same look as in a grading application

A creative LUT built for Rec.709 replaces the view transform, so:

- set **Color Management > View Transform** to **Standard**, and
- set **LUT Input** to `sRGB` (plain) or `AgX Base sRGB` (AgX tone mapping first,
  then the LUT), and **LUT Output** to `sRGB`.

## Export as .cube

Select a node group in the Compositor and press **Export** in the sidebar's LUT
tab. To export plain nodes (Curves, Color Balance, Hue/Saturation, …), select them
and press **Ctrl+G** to group them first.

Options:

- **LUT Size**: grid points per axis. 33 is the usual choice; 65 is finer.
- **LUT Input / LUT Output**: the colour spaces of the exported file. For a LUT
  group these default to the spaces it was imported with, so importing and
  exporting a LUT gives back the same table.

The current values of the group's inputs (such as Strength) are used.

Only colour operations can be stored in a LUT: anything that depends on the pixel's
own colour is captured, but Blur, Glare, Vignette, masks and other filters that look
at neighbouring pixels or at the pixel's position cannot be.

Exporting renders a small temporary scene, so the Render Result image afterwards
shows the bake, not your last render.

## How it works

Each LUT becomes a chain of stages inside the node group (1D, 3D, matrix, CDL),
each in its own labelled frame.

- **3D LUT**: the table is an image holding the N blue slices in a grid
  (198×198 pixels for 33³, 585×585 for 65³, small enough for any GPU). Map UV
  samples the two slices around each pixel's blue value with bilinear
  interpolation, and a Mix node blends them: trilinear interpolation.
- **1D LUT**: an image of up to 4096 samples per row, sampled once per channel.
  For half-float domain tables the sample position is the input's half-float
  code, computed with Math nodes.
- **Matrix and CDL**: Math nodes only.

Colours are converted to straight alpha before the LUT and back to premultiplied
after it.

## Tests

The tests render through Blender's compositor and compare with a numpy
reference implementation:

```
pip install bpy==5.3.0 opencolorio
python lut_node/tests/test_lut_node.py
```

OpenColorIO is optional; without it the comparisons with it are skipped.
