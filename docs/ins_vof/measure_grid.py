"""Check the three-dimensional study against raw AMR cells and MPI histories."""

import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
import yaml

from grid_study import ROOT, inputs
from sheet_profile import measure


def slab_profile(binary, path, mesh, block):
    """Integrate each cross-section along the two-period uniform filament."""
    raw = subprocess.check_output([binary, path, "--cells"])
    nx, ny, nz = block
    offset = sum(block) + 3
    data = np.frombuffer(raw, dtype="=f8").reshape(-1, offset + 8*nx*ny*nz)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite leaf data in {path}")
    width = (np.array(mesh["high_corner"]) - mesh["low_corner"]) / mesh["num_cells"]
    faces = np.split(data[:, :offset], [nx+1, nx+ny+2], axis=1)
    index = []
    for axis, x in enumerate(faces):
        if not np.allclose(np.diff(x), width[0], rtol=1.e-10, atol=0):
            raise ValueError(f"Inconsistent uniform spacing in {path}")
        indices = (x[:, 0] - mesh["low_corner"][axis]) / (width[0]*block[axis])
        if not np.allclose(indices, indices.round(), rtol=0, atol=1.e-8):
            raise ValueError(f"Misaligned axial stations in {path}")
        index.append(indices.round().astype(int))
    shape = np.array(mesh["num_cells"]) // block
    ids = np.ravel_multi_index(tuple(index), shape)
    if not np.array_equal(np.sort(ids), np.arange(np.prod(shape))):
        raise ValueError(f"Missing or duplicate blocks in {path}")
    fields = data[:, offset:].reshape(-1, 8, nz, ny, nx)
    c = fields[:, 0]
    if c.min() < 0 or c.max() > 1 or np.any(fields[:, 7] != 0):
        raise ValueError(f"Unexpected volume fraction or AMR level in {path}")
    # Keep all C, including the fractions below the component threshold.
    area = np.zeros((shape[0], nx))
    peak = np.zeros_like(area)
    np.add.at(area, index[0], c.sum(axis=(1, 2)))
    np.maximum.at(peak, index[0], c.max(axis=(1, 2)))
    dx = width[0]*1.e6
    diameter = 2*dx*np.sqrt(area.reshape(2, -1)/np.pi)
    neck = diameter.min(axis=1)
    barrier = peak.reshape(2, -1).min(axis=1)
    return dict(dx_um=dx, d_min_um=neck.min(), d_other_um=neck.max(),
                neck_cells=neck.min()/dx, barrier_max_c=barrier.max(),
                volume_m3=area.sum()*width[0]**3)


def interval(fraction, times, cutoff=0.1):
    """Two substantial connected components for at least three consecutive steps."""
    hits = fraction >= cutoff
    starts = np.flatnonzero(hits[:-2] & hits[1:-1] & hits[2:])
    if not len(starts):
        return None, None
    k = int(starts[0])
    if not k:
        raise ValueError("Already separated at initialization")
    return times[k-1]*1.e6, times[k]*1.e6


def read_table(path):
    data = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=","))
    if not len(data) or not all(np.isfinite(data[k]).all() for k in data.dtype.names):
        raise ValueError(f"Incomplete or nonfinite data in {path}")
    return data


def study_case(work, binary, name, case):
    folder = work / name
    if yaml.safe_load((work / f"{name}.yaml").read_text()) != case:
        raise ValueError(f"Unexpected input for {name}")
    history = read_table(folder / "history.csv")
    end = case["time"]["end"]
    steps = history["step"]
    time = history["time"]
    if (not np.array_equal(steps, np.arange(len(history))) or time[0] != 0 or
            np.any(np.diff(time) <= 0) or abs(time[-1]/end - 1) > 1.e-11 or
            not np.allclose(np.diff(time), history["dt"][1:], rtol=1.e-10, atol=end*1.e-12)):
        raise ValueError(f"Invalid simulation clock in {name}")
    # Some archived histories have a final roundoff-only step after the
    # requested output time. Keep the last fully advanced face projection.
    extra = int(history["dt"][-1] < end*1.e-12)
    if extra:
        history = history[:-1]
    times = history["time"]
    dt = history["dt"][1:]
    initial = history["liquid_volume"][0]
    drift = np.max(np.abs(history["liquid_volume"]/initial-1))
    defect = np.max(dt*history["max_abs_div"][1:])
    if (drift > 1.e-10 or defect > 1.01*case["projection"]["tolerance"]
            or history["c_min"].min() < 0 or history["c_max"].max() > 1
            or abs(times[-1]/end-1) > 1.e-11):
        raise ValueError(f"Mass, divergence, bounds or time check failed in {name}")
    fragments = read_table(folder / "fragments.csv")
    filament = "waves" in case["droplet"]
    heads = fragments[fragments["fragment"] == 1]
    interval_steps = case["output"].get("fragment_interval", case["output"]["plot_interval"])
    expected = np.union1d(np.arange(0, len(history), interval_steps), [len(history)-1])
    if not np.array_equal(heads["step"][heads["step"] < len(history)], expected):
        raise ValueError(f"Missing component data in {name}")
    if not np.allclose(fragments["time"], time[fragments["step"].astype(int)],
                       rtol=1.e-11, atol=end*1.e-13):
        raise ValueError(f"Components and flow times differ in {name}")
    second = np.zeros(len(time))
    rows = fragments[fragments["fragment"] == 2]
    second[rows["step"].astype(int)] = rows["volume"]/initial
    second = second[:len(history)]
    mesh = case["mesh"]
    level = case["amr"].get("max_level", 0)
    dx = (mesh["high_corner"][0] - mesh["low_corner"][0])*1.e6/(mesh["num_cells"][0]*2**level)
    summary = dict(case=name, dx_um=dx, end_us=times[-1]*1.e6, steps=len(dt),
                   extra_roundoff_steps=extra, dt_min_ns=dt.min()*1.e9, dt_max_ns=dt.max()*1.e9,
                   max_volume_drift=drift, max_dt_div=defect, c_min=history["c_min"].min(),
                   c_max=history["c_max"].max(), max_blocks=int(history["blocks"].max()),
                   max_second_fraction=second.max(), initial_volume_m3=initial)
    if filament:
        for percent in (5, 10, 20):
            lo, hi = interval(second, times, percent/100)
            summary[f"last_joined_{percent}_us"] = lo
            summary[f"first_split_{percent}_us"] = hi
        last = fragments[fragments["step"] == len(history)-1]
        for k in (1, 2):
            row = last[last["fragment"] == k]
            summary[f"drop{k}_radius_um"] = float(row["equivalent_radius"][0])*1.e6 if len(row) else None
        summary["initial_neck_cells"] = 2*case["droplet"]["radius"]*(1-case["droplet"]["modulation"])*1.e6/dx
    snapshots = []
    stride = case["output"]["plot_interval"]
    for step in np.union1d(np.arange(0, len(history), stride), [len(history)-1]):
        path = folder / f"plt{step:05d}.silo"
        if filament:
            row = slab_profile(binary, path, mesh, case["amr"]["block_cells"])
        else:
            row = measure(binary, path)
            if row["mixed_coarse"]:
                raise ValueError(f"Mixed cells at coarse resolution in {path}")
        flow = history[step]
        if abs(row["volume_m3"]/flow["liquid_volume"]-1) > 1.e-10 or abs(row["dx_um"]/dx-1) > 1.e-10:
            raise ValueError(f"Inconsistent Silo volume or cell size in {path}")
        snapshots.append(dict(case=name, step=step, time_us=flow["time"]*1.e6,
                              radial_rms_um=flow["r_rms"]*1.e6, axial_rms_um=flow["z_rms"]*1.e6,
                              second_fraction=second[step], **row))
    return summary, snapshots


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/ins-vof/extract_vof_slice")
    parser.add_argument("--cases", nargs="+", choices=list(dict(inputs(True))))
    args = parser.parse_args()
    work = args.directory.resolve()
    for name, case in inputs(include_controls=bool(args.cases)):
        if args.cases and name not in args.cases:
            continue
        summary, frames = study_case(work, args.binary.resolve(), name, case)
        write_csv(work / name / "checks.csv", [summary])
        write_csv(work / name / "profiles.csv", frames)
        print(name, summary, frames[-1], flush=True)


if __name__ == "__main__":
    main()
