#!/usr/bin/env python3
"""Validate a lid-driven cavity Re=1000 result against Ghia et al. (1982).

Reads a composited plotfile produced by extract_silo_2d and compares the
centerline velocity profiles with the published 17-point reference tables.
Writes an overlay plot and exits nonzero when the RMS errors exceed the
selected tolerances.

Usage:
    validate_cavity.py <out_base> <image_out.png> [--u-rms-max 0.08] [--v-rms-max 0.08]
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ghia, Ghia & Shin (1982), Table I: u/U along x=0.5, Re=1000.
GHIA_U = np.array(
    [
        (1.0000, 1.00000),
        (0.9766, 0.65928),
        (0.9688, 0.57492),
        (0.9609, 0.51117),
        (0.9531, 0.46604),
        (0.8516, 0.33304),
        (0.7344, 0.18719),
        (0.6172, 0.05702),
        (0.5000, -0.06080),
        (0.4531, -0.10648),
        (0.2813, -0.27805),
        (0.1719, -0.38289),
        (0.1016, -0.29730),
        (0.0703, -0.22220),
        (0.0625, -0.20196),
        (0.0547, -0.18109),
        (0.0000, 0.00000),
    ]
)

# Ghia, Ghia & Shin (1982), Table II: v/U along y=0.5, Re=1000.
GHIA_V = np.array(
    [
        (1.0000, 0.00000),
        (0.9688, -0.21388),
        (0.9609, -0.27669),
        (0.9531, -0.33714),
        (0.9453, -0.39188),
        (0.9063, -0.51500),
        (0.8594, -0.42665),
        (0.8047, -0.31966),
        (0.5000, 0.02526),
        (0.2344, 0.32235),
        (0.2266, 0.33075),
        (0.1563, 0.37095),
        (0.0938, 0.32627),
        (0.0781, 0.30353),
        (0.0703, 0.29012),
        (0.0625, 0.27485),
        (0.0000, 0.00000),
    ]
)


def load_composite(base):
    with open(base + "_meta.txt") as f:
        nx, ny, xlo, ylo, dx, dy = f.readline().split()
    nx, ny = int(nx), int(ny)
    xlo, ylo, dx, dy = float(xlo), float(ylo), float(dx), float(dy)

    def load(var):
        return np.fromfile(f"{base}_{var}.bin", dtype=np.float64).reshape(ny, nx)

    x = xlo + (np.arange(nx) + 0.5) * dx
    y = ylo + (np.arange(ny) + 0.5) * dy
    return x, y, load("u"), load("v")


def bilinear(x, y, q, xq, yq):
    """Bilinearly interpolate cell-centered q(x,y) at scalar (xq,yq)."""
    row_values = np.empty_like(y, dtype=float)
    for iy in range(len(y)):
        row_values[iy] = np.interp(xq, x, q[iy, :], left=np.nan, right=np.nan)
    return float(np.interp(yq, y, row_values, left=np.nan, right=np.nan))


def sample_centerlines(x, y, u, v, positions):
    u_line = np.array([bilinear(x, y, u, 0.5, yy) for yy in positions])
    v_line = np.array([bilinear(x, y, v, xx, 0.5) for xx in positions])
    return u_line, v_line


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("image")
    parser.add_argument("--u-rms-max", type=float, default=0.08)
    parser.add_argument("--v-rms-max", type=float, default=0.08)
    args = parser.parse_args()

    x, y, u, v = load_composite(args.base)
    u_num, v_num = sample_centerlines(x, y, u, v, GHIA_U[:, 0])
    # The positions are the same set of increasing fractions for both tables;
    # sample v independently in case the ordering is edited later.
    _, v_num = sample_centerlines(x, y, u, v, GHIA_V[:, 0])

    # Cell-centered data do not cover wall locations. The Dirichlet wall
    # states are exact by construction, so fill those two endpoints before
    # comparing the 17 published table entries.
    for n, yy in enumerate( GHIA_U[:, 0] ):
        if yy <= 1.0e-12:
            u_num[n] = 0.0
        elif yy >= 1.0 - 1.0e-12:
            u_num[n] = 1.0
    for n, xx in enumerate( GHIA_V[:, 0] ):
        if xx <= 1.0e-12 or xx >= 1.0 - 1.0e-12:
            v_num[n] = 0.0

    u_err = u_num - GHIA_U[:, 1]
    v_err = v_num - GHIA_V[:, 1]
    u_rms = float(np.sqrt(np.mean(u_err**2)))
    v_rms = float(np.sqrt(np.mean(v_err**2)))
    u_max = float(np.max(np.abs(u_err)))
    v_max = float(np.max(np.abs(v_err)))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)
    axes[0].plot(GHIA_U[:, 1], GHIA_U[:, 0], "ko", label="Ghia et al. (1982)")
    axes[0].plot(u_num, GHIA_U[:, 0], "r.-", label="HeliosK")
    axes[0].set(xlabel=r"$u/U$", ylabel="y", title="vertical centerline x=0.5")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(GHIA_V[:, 0], GHIA_V[:, 1], "ko", label="Ghia et al. (1982)")
    axes[1].plot(GHIA_V[:, 0], v_num, "r.-", label="HeliosK")
    axes[1].set(xlabel="x", ylabel=r"$v/U$", title="horizontal centerline y=0.5")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.savefig(args.image, dpi=180)

    print(f"u centerline RMS={u_rms:.5f}, max={u_max:.5f}")
    print(f"v centerline RMS={v_rms:.5f}, max={v_max:.5f}")
    print(f"wrote {args.image}")

    ok = u_rms <= args.u_rms_max and v_rms <= args.v_rms_max
    print("PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
