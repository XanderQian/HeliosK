#!/usr/bin/env python3
"""Check short axisymmetric tin runs against a dark control and SI budgets."""

import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import yaml


def smoke(executable, directory, groups, control=False):
    case = yaml.safe_load(Path("examples/tin_feos_6mJ_2d.yaml").read_text())
    case["mesh"].update(low=[130e-6, 0.0], high=[370e-6, 120e-6], ncells=[96, 48])
    case["time"]["max_steps"] = 15
    case["output"].update(dir=str(directory), plot_time_interval=0.0)
    laser = case["laser"]
    if control:
        # Leave the peak at 15 ns, outside this 250 ps observation window.
        case["time"].update(cfl=0.05, max_time=2.501e-10)
    else:
        laser["pulses"][0]["peak_time"] = 0.0
    laser["beams"][0]["num_rays"] = 2048
    label = "control" if control else str(groups)
    summary = directory / f"laser{label}.csv"
    laser["diagnostics"]["summary_csv"] = str(summary)
    radiation = case["radiation"]
    radiation["groups"] = groups
    if groups == 1:
        del radiation["opacity_table"]
        radiation["gray_opacity"] = 100.0
    else:
        radiation["opacity_table"] = f"data/opacity/sn{groups}.bin"

    path = directory / f"sn{label}.yaml"
    path.write_text(yaml.safe_dump(case))
    start = time.monotonic()
    run = subprocess.run([executable, path], text=True, stdout=subprocess.PIPE,
                         check=True, timeout=28)
    elapsed = time.monotonic() - start
    line = next(s for s in run.stdout.splitlines() if s.startswith("FEOS "))
    state = {k: float(v) for k, v in (item.split("=") for item in line.split()[1:])}
    with summary.open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if len(rows) != 15 or state["step"] != 15 or any(
        not math.isfinite(v) for row in [state, *rows] for v in row.values()
    ):
        raise RuntimeError(f"Invalid result for {label}")
    if abs(state["dm_kg"]) > 1e-10 * state["mass_kg"]:
        raise RuntimeError(f"Mass imbalance for {label}")

    def energy(name):
        return math.fsum(r["dt"] * r[name + "_power"] for r in rows)

    incident = energy("input")
    if control:
        if incident or state["deposition_J"] or state["plume_change_kg"]:
            raise RuntimeError("Unexpected illumination or hot plume in control")
        print(f"control elapsed_s={elapsed:.2f}")
        print(line, flush=True)
        return
    reflected = energy("reflected")
    wave = energy("wave_absorbed")
    deposited = energy("deposited")
    ib = deposited - wave
    error = max(abs(r["relative_error"]) for r in rows)
    if min(reflected, wave, ib, state["radiation_change_J"], state["escape_J"],
           state["exterior_change_kg"], state["plume_change_kg"], state["plume_Z"],
           state["vapor_change_kg"]) <= 0:
        raise RuntimeError(f"Missing energy or mass transfer for {groups} groups")
    if (error > 1e-9 or abs(state["residual_J"]) > 1e-8 * deposited
            or not math.isclose(deposited, state["deposition_J"], rel_tol=1e-10)):
        raise RuntimeError(f"Energy imbalance for {groups} groups")
    print(f"groups={groups} elapsed_s={elapsed:.2f} input_J={incident:.12g} "
          f"reflected_J={reflected:.12g} wave_J={wave:.12g} IB_J={ib:.12g} "
          f"laser_error={error:.3g} relative_residual={state['residual_J']/deposited:.3g}")
    print(line, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/smoke_tin_feos.py PATH_TO_HELIOSK")
    binary = Path(sys.argv[1]).resolve()
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OMP_PROC_BIND", "spread")
    os.environ.setdefault("OMP_PLACES", "threads")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="test_heliosk_feos_") as tmp:
        os.environ["TMPDIR"] = tmp
        smoke(binary, Path(tmp), 1, control=True)
        for count in (1, 8, 20):
            smoke(binary, Path(tmp), count)
