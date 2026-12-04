"""Reference implementation of LUT stages in numpy (float64), for the tests.

The compositor nodes must give the same result as this, and this must give
the same result as OpenColorIO for the files it reads.
"""

import numpy as np

from lut_node.parsers import Stage1D, Stage3D, StageCDL, StageMatrix

LUMA = np.array([0.2126, 0.7152, 0.0722])


def half_index(x):
    """Fractional position of x among the half-float codes (OpenColorIO's half domain)."""
    a = np.minimum(np.abs(x), 65504.0)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -14)))
    bits = (e + 14) * 1024 + a * 2.0 ** (10 - e)
    return bits + np.where(x < 0, 32768, 0)


def lerp_table(table, idx):
    m = len(table)
    idx = np.clip(idx, 0, m - 1)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, m - 1)
    f = idx - i0
    return table[i0] * (1 - f) + table[i1] * f


def apply_1d(s, rgb):
    out = np.empty_like(rgb)
    for c in range(3):
        if s.half_domain:
            idx = half_index(rgb[..., c])
        else:
            t = np.clip((rgb[..., c] - s.lo[c]) / (s.hi[c] - s.lo[c]), 0, 1)
            idx = t * (len(s.table) - 1)
        out[..., c] = lerp_table(s.table[:, c].astype(np.float64), idx)
    return out


def apply_3d(s, rgb):
    table = s.table.astype(np.float64)
    n = table.shape[0]
    t = np.clip((rgb - s.lo) / (s.hi - s.lo), 0, 1) * (n - 1)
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


def apply_matrix(s, rgb):
    m = s.matrix.astype(np.float64)
    return rgb @ m[:, :3].T + m[:, 3]


def apply_cdl(s, rgb):
    v = rgb * s.slope + s.offset
    if s.clamp:
        v = np.clip(v, 0, 1)
    with np.errstate(invalid="ignore"):
        v = np.where(v > 0, np.abs(v) ** s.power, v)
    luma = (v * LUMA).sum(axis=-1, keepdims=True)
    v = luma + s.saturation * (v - luma)
    return np.clip(v, 0, 1) if s.clamp else v


def apply(lut, rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    for s in lut.stages:
        if isinstance(s, Stage1D):
            rgb = apply_1d(s, rgb)
        elif isinstance(s, Stage3D):
            rgb = apply_3d(s, rgb)
        elif isinstance(s, StageMatrix):
            rgb = apply_matrix(s, rgb)
        elif isinstance(s, StageCDL):
            rgb = apply_cdl(s, rgb)
    return rgb
