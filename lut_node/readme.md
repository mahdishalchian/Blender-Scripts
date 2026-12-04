# LUT Node

A Blender 5.3 add-on that imports LUT files as **compositor node groups**, and
exports any colour-grading node group as a `.cube` LUT.

The LUT is applied by ordinary compositor nodes, and its table is stored in an
image packed into the `.blend` file. A file that uses the node renders the same
on a computer without this add-on.

## Supported formats

| Format | Notes |
|---|---|
| `.cube` (Adobe, Resolve, Iridas) | 1D, 3D, and 1D shaper + 3D; `DOMAIN_MIN/MAX`, `LUT_1D/3D_INPUT_RANGE` |
| Hald CLUT image (`.png`, `.tif`, `.exr`, …) | Any level (square image, side = level³) |

More formats (`.3dl`, `.csp`, `.spi1d/.spi3d`, CDL, CLF) are planned.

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

A 3D LUT of size N is stored as an image N² wide and N high (N slices side by side,
one per blue value). Map UV samples the two slices around each pixel's blue value
with bilinear interpolation, and a Mix node blends them: this is trilinear
interpolation. Colours are converted to straight alpha before the LUT and back to
premultiplied after it.

## Tests

The tests render through Blender's compositor and compare with a numpy
reference implementation:

```
pip install bpy==5.3.0
python lut_node/tests/test_lut_node.py
```
