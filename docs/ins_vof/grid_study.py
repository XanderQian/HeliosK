"""Run the tin study with one MPI rank per assigned CPU slot."""

import argparse
import os
from pathlib import Path
import subprocess
import time

import yaml


ROOT = Path(__file__).resolve().parents[2]


def cases(include_controls=False):
    """Hold the domain, physical properties and seed fixed across each series."""
    for n in (32, 48, 64):
        yield f"sheet{2*n}", "spreading", [n]*3, [8]*3, 5., 900., 30
    for n in (2, 3, 4):
        yield f"thread{40*n}", "filament", [40*n, 12*n, 12*n], [10, 12, 12], 7.5, 3600., 20
    yield "thread120half", "filament", [120, 36, 36], [10, 12, 12], 3.75, 3600., 40
    yield "sheet96half", "spreading", [48]*3, [8]*3, 2.5, 900., 60
    for name in ("rim96quiet", "rim96seed"):
        yield name, "spreading", [48]*3, [8]*3, 5., 1500., 30
    if include_controls:
        yield "sheet96sync", "spreading", [48]*3, [8]*3, 2.5, 900., 60
        yield "rim128seed", "spreading", [64]*3, [8]*3, 5., 1500., 30


def inputs(include_controls=False):
    for name, family, grid, block, dt, end, interval in cases(include_controls):
        data = yaml.safe_load((ROOT / "examples" / f"tin_{family}_3d.yaml").read_text())
        data["mesh"]["num_cells"] = grid
        data["amr"]["block_cells"] = block
        data["time"].update(max_dt=dt / 1.e9, end=end / 1.e9, max_steps=3000)
        data["output"].update(plot_interval=interval, directory=name)
        if family == "filament":
            data["output"]["fragment_interval"] = 1
        if name == "sheet96sync":
            data["time"]["cfl"] = .2
            data["amr"]["regrid_interval"] = 4
        if name.startswith("rim"):
            data["output"]["fragment_interval"] = 1
            if name.endswith("quiet"):
                data["droplet"]["perturbation"] = 0.
        yield name, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--solver", type=Path, default=ROOT / "build/ins-vof/heliosk")
    parser.add_argument("--ranks", type=int, help="MPI ranks, defaulting to the PBS allocation")
    parser.add_argument("--cases", nargs="+", choices=[case[0] for case in cases(True)])
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    nodefile = os.environ.get("PBS_NODEFILE")
    slots = len(Path(nodefile).read_text().splitlines()) if nodefile else None
    ranks = args.ranks if args.ranks is not None else (slots or 8)
    if ranks < 1 or (slots is not None and ranks > slots):
        parser.error("MPI rank count must be positive and fit the PBS allocation")
    work = args.directory.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_PROC_BIND="false")
    for name, data in inputs(include_controls=bool(args.cases)):
        if args.cases and name not in args.cases:
            continue
        path = work / f"{name}.yaml"
        if path.exists() and yaml.safe_load(path.read_text()) != data:
            raise ValueError(f"Existing input differs: {path}")
        if not path.exists():
            path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
        if args.inputs_only:
            continue
        if (work / name).exists():
            raise FileExistsError(f"Select a fresh directory or omit completed case {name}")
        start = time.monotonic()
        print(f"Starting {name} on {ranks} MPI ranks", flush=True)
        with (work / f"{name}.log").open("w") as log:
            subprocess.run(["mpiexec", "-np", str(ranks), args.solver.resolve(), path],
                           cwd=work, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f"Finished {name} in {time.monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
