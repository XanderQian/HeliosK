"""Plot measured cell averages in physical sections of the two MPI examples."""

import csv
from io import StringIO
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


def section(binary, folder, step, axis):
    text = subprocess.check_output(
        [binary, folder / f"plt{step:05d}.silo", axis, "0"], text=True
    )
    data = np.loadtxt(StringIO(text), delimiter=",", skiprows=1)
    x0, x1, y0, y1 = data[:, :4].T * 1.e6
    area = np.sum((x1 - x0) * (y1 - y0))
    assert np.isclose(area, (x1.max()-x0.min()) * (y1.max()-y0.min()))
    assert np.all((data[:, 4] >= 0) & (data[:, 4] <= 1))
    corners = np.stack([x0, y0, x1, y0, x1, y1, x0, y1], axis=1)
    return corners.reshape(-1, 4, 2), data[:, 4]


def main():
    here = Path(__file__).resolve().parent
    build = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else here.parents[1] / "build/ins-vof"
    color = "#18384b"
    cmap = LinearSegmentedColormap.from_list("tin", ["#f3f6f7", "#73c9c0", "#006872"])
    plt.rcParams.update({"font.size": 9, "text.color": color, "axes.labelcolor": color,
                         "xtick.color": color, "ytick.color": color, "axes.edgecolor": "#c8d5db"})
    fig = plt.figure(figsize=(10, 5.05), facecolor="white")
    cases = [
        ("tin_spreading", "y", (0, 20, 60), (64, 40), 0.51, 0.37),
        ("tin_filament", "z", (0, 120, 200), (40, 12), 0.155, 0.18),
    ]
    for row, (case, axis, steps, (x, y), bottom, height) in enumerate(cases):
        folder = build / case
        with (folder / "history.csv").open() as stream:
            times = {int(r["step"]): float(r["time"]) * 1.e6 for r in csv.DictReader(stream)}
        for col, step in enumerate(steps):
            ax = fig.add_axes([0.065 + 0.318 * col, bottom, 0.28, height])
            boxes, c = section(build / "extract_vof_slice", folder, step, axis)
            image = PolyCollection(boxes, array=c, cmap=cmap, norm=Normalize(0, 1),
                                   linewidths=0, antialiased=False, rasterized=True)
            ax.add_collection(image)
            ax.set(xlim=(-x, x), ylim=(-y, y), aspect="equal")
            ax.set_title(f"{times[step]:.2f} μs", size=10, pad=5, color=color)
            if col == 0:
                ax.set_ylabel(("z" if row == 0 else "y") + " (μm)")
            ax.set_xticks([-50, -25, 0, 25, 50] if row == 0 else [-40,-20,0,20,40])
            ax.set_yticks([-30, 0, 30] if row == 0 else [-10,0,10])
            ax.tick_params(length=2.5, pad=3)
    fig.text(0.065, 0.963, "A    Post-impulse tin drop     /     x–z section", weight="bold", size=11)
    fig.text(0.065, 0.418, "B    Periodic tin filament     /     x–y section", weight="bold", size=11)
    fig.text(0.065, 0.027, "x (μm)      ·      cell averages at the positive side of the midplane")
    fig.text(0.66, 0.027, "Liquid fraction C")
    bar = fig.colorbar(image, cax=fig.add_axes([0.79, 0.032, 0.18, 0.022]),
                       ticks=[0, 0.5, 1], orientation="horizontal")
    bar.ax.tick_params(length=2, labelsize=8, pad=1)
    fig.savefig(here / "sections.png", dpi=210, bbox_inches="tight", pad_inches=0.08)


if __name__ == "__main__":
    main()
