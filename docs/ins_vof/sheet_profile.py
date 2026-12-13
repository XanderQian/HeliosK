"""Measure the z projection of a centred tin drop from cubic 8³ Silo blocks.

Lengths inside the integrals are in micrometres. All columns use the original
cell-average C, including small fractions and disconnected components.
"""

from math import comb
import subprocess

import numpy as np


def _projection(binary, path):
    """Check the octree tiling and integrate each leaf along z exactly once."""
    raw = subprocess.check_output([binary, path, "--cells"])
    data = np.frombuffer(raw, dtype="=f8").reshape(-1, 27 + 8 * 512)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError(f"Missing or nonfinite leaf data in {path}")
    faces = data[:, :27].reshape(-1, 3, 9) * 1.e6
    # Silo varies x fastest. Expose each block in (x, y, z) order.
    fields = data[:, 27:].reshape(-1, 8, 8, 8, 8).transpose(0, 1, 4, 3, 2)
    c = fields[:, 0]
    level = fields[:, 7, 0, 0, 0].astype(int)
    if (c.min() < 0 or c.max() > 1 or level.min() < 0 or level.max() > 20
            or not np.all(fields[:, 7] == level[:, None, None, None])):
        raise ValueError(f"Invalid C or AMR level in {path}")

    width = np.diff(faces, axis=2)
    dx = float(np.min(width[:, 0, 0]))
    scale = 2 ** (level.max() - level)
    if dx <= 0 or not np.allclose(width, dx * scale[:, None, None], rtol=1.e-10, atol=0):
        raise ValueError(f"Inconsistent cubic spacing in {path}")
    low = faces[:, :, 0].min(axis=0)
    begin = (faces[:, :, 0] - low) / (8 * dx)
    if not np.allclose(begin, np.rint(begin), rtol=0, atol=1.e-8):
        raise ValueError(f"Misaligned leaf blocks in {path}")
    begin = np.rint(begin).astype(int)
    shape = (begin + scale[:, None]).max(axis=0)
    covered = np.zeros(shape, dtype=bool)
    height = np.zeros(8 * shape[:2])
    peak = np.zeros_like(height)
    wet = np.empty(8 * shape, dtype=bool)
    for block, ((i, j, k), s) in enumerate(zip(begin, scale)):
        region = covered[i:i+s, j:j+s, k:k+s]
        if region.any():
            raise ValueError(f"Overlapping leaf blocks in {path}")
        region[:] = True
        x, y, z = (slice(8 * a, 8 * (a + s)) for a in (i, j, k))
        column = c[block].sum(axis=2) * (s * dx)
        height[x, y] += column.repeat(s, 0).repeat(s, 1)
        top = c[block].max(axis=2).repeat(s, 0).repeat(s, 1)
        np.maximum(peak[x, y], top, out=peak[x, y])
        wet[x, y, z] = (c[block] >= 0.5).repeat(s, 0).repeat(s, 1).repeat(s, 2)
    volume = np.sum(c.sum(axis=(1, 2, 3)) * (scale * dx)**3)
    if not covered.all() or volume <= 0 or abs(height.sum() * dx**2 / volume - 1) > 1.e-11:
        raise ValueError(f"Incomplete or nonconservative projection in {path}")
    mixed_coarse = np.count_nonzero(((c > 0) & (c < 1))[scale > 1])
    segments = wet[:, :, 0].astype(int) + (wet[:, :, 1:] & ~wet[:, :, :-1]).sum(axis=2)
    edges = [low[d] + dx * np.arange(8 * shape[d] + 1) for d in (0, 1)]
    return height, peak, segments, edges, dx, float(volume), int(mixed_coarse)


def _edge(peak, x, y, dx, threshold=0.5):
    """Sample the first exit from the projected core, retaining gap warnings."""
    angles = (2*np.pi/720) * np.arange(720)
    radius = np.arange(0., min(-x[0], -y[0], x[-1], y[-1]) - dx, dx/8)
    u = (np.cos(angles[:, None])*radius - x[0])/dx - 0.5
    v = (np.sin(angles[:, None])*radius - y[0])/dx - 0.5
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    u, v = u-i, v-j
    samples = ((1-u)*((1-v)*peak[i, j] + v*peak[i, j+1]) +
               u*((1-v)*peak[i+1, j] + v*peak[i+1, j+1]))
    inside = samples >= threshold
    if not inside[:, 0].all() or inside[:, -1].any():
        raise ValueError("The projected core is open at the axis or reaches the scan limit")
    rays, hi = np.arange(len(angles)), np.argmax(~inside, axis=1)
    a, b = samples[rays, hi-1], samples[rays, hi]
    r = radius[hi-1] + (dx/8)*(a-threshold)/(a-b)
    modes = 2*np.abs(np.fft.rfft(r))/len(r)
    # Re-entry makes the first exit different from the outermost occupied radius.
    reentry = np.any(~inside[:, :-1] & inside[:, 1:], axis=1)
    return dict(edge_mean_um=float(r.mean()), edge_max_um=float(r.max()),
                edge4_um=float(modes[4]), edge6_um=float(modes[6]),
                reentry_rays=int(reentry.sum()))


def _disk(x, y, radius):
    """Disk area in each projected cell via the signed rectangle primitive."""
    def integral(t):
        # Integral of sqrt(radius² - u²) from u=0 to t.
        other = np.sqrt(np.maximum(0., (radius - t) * (radius + t)))
        return 0.5 * (t * other + radius**2 * np.arctan2(t, other))

    a = np.minimum(np.abs(x[:, None]), radius)
    b = np.minimum(np.abs(y[None, :]), radius)
    chord = np.sqrt(np.maximum(0., radius**2 - b**2))
    area = np.where(a <= chord, a * b, chord * b + integral(a) - integral(chord))
    area *= np.sign(x[:, None]) * np.sign(y[None, :])
    return np.maximum(0., np.diff(np.diff(area, axis=0), axis=1))


def _mode(height, x, y, m):
    """Absolute complex moment of order m normalized by the radial moment.

    Integrating monomials over whole cells removes angular sampling choices.
    This measures bulk anisotropy, not the number of rim ligaments.
    """
    def power(edges, degree):
        return np.diff(edges**(degree + 1)) / (degree + 1)

    angular, radial = 0j, 0.
    for k in range(m + 1):
        moment = np.sum(height * power(x, m - k)[:, None] * power(y, k)[None, :])
        angular += comb(m, k) * (1j)**k * moment
        if k % 2 == 0:
            radial += comb(m // 2, k // 2) * moment
    return float(abs(angular) / radial)


def measure(binary, path):
    """Return projected thickness, volume radius, sampling and angular checks.

    The centre is a fixed 16 µm square. The middle is the annulus 16–24 µm.
    R95 encloses 95% of liquid volume in a cylinder about the incident axis.
    Resolution counts are equivalent thickness divided by finest spacing.
    A split column contains two or more separate runs of C >= 0.5 along z.
    """
    h, peak, segments, (x, y), dx, volume, coarse = _projection(binary, path)
    center = np.outer(np.diff(x.clip(-8, 8)), np.diff(y.clip(-8, 8)))
    mid = np.maximum(0., _disk(x, y, 24) - _disk(x, y, 16))
    if (abs(center.sum() - 16**2) > 1.e-8
            or abs(mid.sum() - np.pi * (24**2 - 16**2)) > 1.e-8):
        raise ValueError(f"Measurement apertures not covered in {path}")
    hc = float(np.average(h, weights=center))
    hm = float(np.average(h, weights=mid))
    selected = center + mid > 1.e-10 * dx**2
    lo, hi = 0., float(np.hypot(np.abs(x).max(), np.abs(y).max()))
    for _ in range(40):
        r = (lo + hi) / 2
        if np.sum(h * _disk(x, y, r)) < 0.95 * volume:
            lo = r
        else:
            hi = r
    return dict(dx_um=dx, h_center_um=hc, h_mid_um=hm, r95_um=(lo + hi) / 2,
                h_center_cells=hc / dx, h_mid_cells=hm / dx,
                min_layer_cells=float(h[selected].min() / dx),
                split_columns=int(np.count_nonzero(segments[selected] > 1)),
                volume_m3=volume * 1.e-18, mixed_coarse=coarse,
                m4=_mode(h, x, y, 4), m6=_mode(h, x, y, 6), **_edge(peak, x, y, dx))
