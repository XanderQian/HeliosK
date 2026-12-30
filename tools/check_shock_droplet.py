#!/usr/bin/env python3
"""Audit HDF5 frames of examples/shock_droplet_cut_2d.yaml on native AMR leaves.

Run with Python, h5py and NumPy.  Quantities are SI, per unit axial length.
No ghost fluid, interpolation, symmetry reconstruction or pressure clipping
is used to measure either material.
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

P0 = 101325.0
GAMMA = 1.4
RHO0 = 1.225
MACH = 2.0
SPEED = MACH * np.sqrt(GAMMA * P0 / RHO0)
P2 = P0 * (1 + 2 * GAMMA / (GAMMA + 1) * (MACH**2 - 1))
CONTACT = (0.003 - 0.0005 - 0.002) / SPEED
INTERVAL = 25e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reflected_pressure(x, y, width, fraction, pressure):
    """Compare overlapping liquid volumes across y = 2 mm.

    Match the actual leaves by their spatial footprint. A coarse cell has
    one constant pressure on its entire footprint, including where the
    reflected leaf is finer. Neither gas nor the inactive phase is sampled.
    """
    active = np.flatnonzero(fraction > 0)
    h = width.min()
    ny = round(.004 / h)
    scale = np.rint(width[active] / h).astype(int)
    i = np.rint(x[active] / h - .5 * scale).astype(int)
    j = np.rint(y[active] / h - .5 * scale).astype(int)
    bottom = min(j.min(), ny - (j + scale).max())
    i -= i.min()
    j -= bottom
    owner = np.full((ny - 2 * bottom, (i + scale).max()), -1, dtype=int)
    for size in np.unique(scale):
        use = scale == size
        for dx in range(size):
            for dy in range(size):
                owner[j[use] + dy, i[use] + dx] = active[use]
    upper = owner[len(owner)//2:]
    lower = owner[:len(owner)//2][::-1]
    common = (upper >= 0) & (lower >= 0)
    a, b = upper[common], lower[common]
    require(a.size > 0, "no reflected liquid cells")
    weights = np.minimum(fraction[a], fraction[b])
    difference = np.abs(pressure[a] - pressure[b])
    return np.sqrt(np.average(difference**2, weights=weights)), difference.max()


def measure(path, frame, level):
    with h5py.File(path, "r") as h:
        time = h["time"][0]
        step = int(h["cycle"][0])
        low, cells, spacing = (h[k][:] for k in ("low", "cells", "spacing"))
        offsets = h["offset"][:]
        levels = h["level"][:]
        require(np.isclose(time, frame * INTERVAL, rtol=0, atol=1e-18), "frame time")
        require(levels.max() == level and levels.min() >= 0, "refinement levels")
        require(np.allclose(spacing * np.exp2(levels[:, None]), 0.008 / 512,
                            rtol=1e-13, atol=0), "cell spacing")
        size = cells.prod(axis=1)
        require(np.array_equal(offsets, size.cumsum() - size), "patch offsets")
        fields = {k: v[:] for k, v in h["fields"].items()}
        require(all(len(v) == size.sum() and np.isfinite(v).all()
                    for v in fields.values()), "nonfinite or incomplete fields")

    area = np.repeat(spacing.prod(axis=1), size)
    require(abs(area.sum() / (0.008 * 0.004) - 1) < 1e-13, "domain area")
    a = fields["volume_fraction"]
    require(np.all((0 <= a) & (a <= 1)), "cut volume outside [0, 1]")
    water, air = a > 0, a < 1
    for phase, active, offset in (("liquid", water, 6e8), ("gas", air, 0)):
        require((fields[phase + "_rho"][active] > 0).all(), f"{phase} density")
        require((fields[phase + "_p"][active] + offset > 0).all(), f"{phase} p+p_inf")
        for key in ("rho", "u", "v", "p"):
            require((fields[phase + "_" + key][~active] == 0).all(),
                    f"residual {phase} {key} in an absent subcell")
    for key in ("rho", "u", "v", "p"):
        require(np.array_equal(fields[key], np.where(a >= 0.5,
                fields["liquid_" + key], fields["gas_" + key])), f"display {key}")
    if level:
        require((fields["amr_level"][air & water] == level).all(),
                "cut cell outside the finest level")

    patch = np.repeat(np.arange(len(cells)), size)
    local = np.arange(len(a)) - offsets.astype(np.int64)[patch]
    x = low[patch, 0] + (local % cells[patch, 0] + 0.5) * spacing[patch, 0]
    y = low[patch, 1] + (local // cells[patch, 0] + 0.5) * spacing[patch, 1]
    if not frame:
        downstream = (x < 0.002) & air
        require(np.allclose(fields["gas_p"][downstream], P2), "shock pressure")
        require(np.allclose(fields["gas_rho"][downstream], RHO0 * 8 / 3), "shock density")
        require(np.allclose(fields["gas_u"][downstream], SPEED * 5 / 8), "shock speed")
        require(np.allclose(fields["gas_p"][~downstream & air], P0), "upstream gas")
        require(np.allclose(fields["liquid_p"][water], P0), "initial water pressure")
    liquid_mass = area * a * fields["liquid_rho"]
    mass = liquid_mass.sum()
    rms, worst = reflected_pressure(x, y, spacing[patch, 0], a, fields["liquid_p"])
    band = (y < 0.00025) & (fields["gas_p"] > 0.5 * (P2 + P0))
    front = np.max(x[band] + 0.5 * spacing[patch[band], 0])
    return dict(time_s=time, step=step, cells=len(a), patches=len(cells),
                min_level=levels.min(), max_level=levels.max(),
                cut_cells=(water & air).sum(), area_m2=np.dot(area, a),
                mass_kg_m=mass, x_cm_m=np.dot(liquid_mass, x) / mass,
                y_cm_m=np.dot(liquid_mass, y) / mass,
                liquid_u_m_s=np.dot(liquid_mass, fields["liquid_u"]) / mass,
                liquid_p_min_Pa=fields["liquid_p"][water].min(),
                liquid_p_max_Pa=fields["liquid_p"][water].max(),
                gas_p_min_Pa=fields["gas_p"][air].min(),
                gas_p_max_Pa=fields["gas_p"][air].max(),
                gas_rho_min=fields["gas_rho"][air].min(),
                liquid_rho_min=fields["liquid_rho"][water].min(),
                incident_front_m=front,
                front_error_m=front - (0.002 + time * SPEED),
                reflected_rms_Pa=rms, reflected_max_Pa=worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    rows = []
    for index, path in enumerate(sorted(args.frames.glob("shock*.h5"))):
        try:
            row = measure(path, index, args.level)
        except Exception as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if rows:
            require(row["step"] > rows[-1]["step"], "nonmonotone steps")
        if not rows:
            initial_mass = row["mass_kg_m"]
        row["relative_mass_change"] = row["mass_kg_m"] / initial_mass - 1
        rows.append(row)
    require(rows, "no frames found")
    with (args.frames / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    drift = max(abs(r["relative_mass_change"]) for r in rows)
    arrival = next((r["time_s"] for r in rows if r["liquid_p_max_Pa"] > 2*P0), None)
    print(f"frames {len(rows)}  steps {rows[-1]['step']}  end {rows[-1]['time_s']:.9g} s")
    print(f"liquid mass {rows[0]['mass_kg_m']:.14g} -> {rows[-1]['mass_kg_m']:.14g} kg/m")
    print(f"max relative mass drift {drift:.6e}")
    low = min(rows, key=lambda r: r["liquid_p_min_Pa"])
    high = max(rows, key=lambda r: r["liquid_p_max_Pa"])
    print(f"liquid pressure range {low['liquid_p_min_Pa']:.9g} Pa at {low['time_s']:.9g} s"
          f" to {high['liquid_p_max_Pa']:.9g} Pa at {high['time_s']:.9g} s")
    print(f"minimum liquid p+p_inf {low['liquid_p_min_Pa'] + 6e8:.9g} Pa")
    print(f"minimum gas p {min(r['gas_p_min_Pa'] for r in rows):.9g} Pa")
    print(f"shock arrival estimate {CONTACT:.8g} s, first liquid p > 2 p0 at {arrival} s")
    print(f"final drop speed {rows[-1]['liquid_u_m_s']:.8g} m/s")
    peak_rms = max(rows, key=lambda r: r["reflected_rms_Pa"])
    peak_error = max(rows, key=lambda r: r["reflected_max_Pa"])
    print(f"peak reflected liquid pressure RMS {peak_rms['reflected_rms_Pa']:.8g} Pa"
          f" at {peak_rms['time_s']:.9g} s")
    print(f"peak reflected liquid pressure difference {peak_error['reflected_max_Pa']:.8g} Pa"
          f" at {peak_error['time_s']:.9g} s")
    if not args.partial:
        require(len(rows) == 121, "incomplete frame sequence")
        require(arrival is not None and abs(arrival - CONTACT) < 1.5e-7,
                "incident shock did not reach the drop on schedule")
        require(abs(rows[20]["front_error_m"]) < 2 * 0.008 / 512,
                "incident shock propagation at 0.5 us")
        require(rows[-1]["liquid_u_m_s"] > 0, "no forward drop momentum")
        require(drift < 1e-10, "liquid mass drift")
        # This normal incidence has mirror symmetry. Conservation and
        # positive acoustic pressure alone miss unstable oblique cuts.
        require(peak_rms["reflected_rms_Pa"] < .05 * (P2 - P0),
                "reflected pressure RMS exceeds 5% of the incident jump")
        require(peak_error["reflected_max_Pa"] < P2 - P0,
                "local pressure asymmetry exceeds the incident jump")


if __name__ == "__main__":
    main()
