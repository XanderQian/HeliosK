"""Plot the liquid geometry and occupied AMR levels from geometry.csv.

python docs/ins_vof/amr_figures.py CASE_DIR output.png [--axis z] [--steps 0 30 60]
python docs/ins_vof/amr_figures.py CASE_DIR thinning.png --forecast
python docs/ins_vof/amr_figures.py NECK_CSV neck.png --neck

By default show the endpoints and the largest tagged area in the middle
half of the elapsed time. Break ties in favour of the temporal midpoint.
Use --neck for the two regrids of the static analytic ligament at time zero.
"""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


PLANE = {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}


def frames(path, axis, steps=None, forecast=False):
    """Read one output step at a time. All geometry columns are in SI."""
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        columns = [header.index(key) for key in
                   ("time", *PLANE[axis], "dx", "thickness", "kind", "level")]
        if forecast:
            if "predicted_thickness" not in header:
                raise ValueError("--forecast requires amr.geometry.predictive")
            columns.append(header.index("predicted_thickness"))
        step_col = header.index("step")
        for step, group in groupby(rows, key=lambda row: int(row[step_col])):
            if steps is not None and step not in steps:
                continue
            data = np.asarray(list(group), dtype=float)[:, columns]
            if (not np.isfinite(data).all() or (data[:, 0] != data[0, 0]).any()
                    or (data[:, 3] <= 0).any() or (data[:, 4] < 0).any()
                    or (data[:, 5:] < 0).any() or (data[:, 5] > 4).any()
                    or (data[:, 5:7] != np.rint(data[:, 5:7])).any()
                    or (forecast and np.any(data[:, 7] > data[:, 4]))):
                raise ValueError(f"Invalid geometry data at step {step}")
            wet = data[data[:, 4] > 0]
            if not len(wet):
                raise ValueError(f"No positive liquid thickness at step {step}")
            yield step, data[0, 0] * 1.e6, wet[:, 1:]


def project(rows):
    """Cover each column footprint on the finest lattice without smoothing.

    Layers intersected by the same ray contribute additively to thickness.
    The class with the highest code and the largest layer level are
    selected independently. No target-level information enters this plot.
    """
    x, y, dx, h, kind, level = rows[:, :6].T
    forecast = rows.shape[1] == 7
    pitch = dx.min()
    x0, y0 = (x - .5*dx).min(), (y - .5*dx).min()
    lattice = np.array([(x - .5*dx - x0) / pitch, (y - .5*dx - y0) / pitch,
                        dx / pitch])
    if not np.allclose(lattice, np.rint(lattice), rtol=0, atol=1.e-3):
        raise ValueError("Column edges do not share an aligned AMR lattice")
    i, j, span = np.rint(lattice).astype(int)
    nx, ny = (i + span).max(), (j + span).max()
    thickness = np.zeros((ny, nx))
    middle = np.zeros((ny, nx), dtype=float if forecast else int)
    levels = np.zeros((ny, nx), dtype=int)
    for size in np.unique(span):
        a = span == size
        ii, jj = i[a], j[a]
        height = h[a] * 1.e6
        tags, occupied = kind[a].astype(int), level[a].astype(int)
        if forecast:
            thinning = (h[a] - rows[a, 6]) * 1.e6
        for di in range(size):
            for dj in range(size):
                at = jj + dj, ii + di
                np.add.at(thickness, at, height)
                if forecast:
                    np.add.at(middle, at, thinning)
                else:
                    np.maximum.at(middle, at, tags)
                np.maximum.at(levels, at, occupied)
    volume = np.sum(h * dx**2)
    if abs(thickness.sum() * 1.e-6 * pitch**2 / volume - 1.) > 5.e-5:
        raise ValueError("Projected liquid volume disagrees with the column data")
    extent = np.array([x0, x0 + nx*pitch, y0, y0 + ny*pitch]) * 1.e6
    return extent, thickness, middle, levels


def select(path, axis):
    """Count each tagged footprint once, including where liquid layers overlap."""
    times, area = {}, {}
    for step, time, rows in frames(path, axis):
        if step in times:
            raise ValueError(f"Non-contiguous rows for step {step}")
        times[step] = time
        _, _, tags, _ = project(rows)
        area[step] = np.count_nonzero(tags) * (rows[:, 2].min() * 1.e6)**2
    ordered = sorted(times)
    if len(ordered) <= 3:
        return ordered
    first, last = ordered[0], ordered[-1]
    mid = .5 * (times[first] + times[last])
    radius = .25 * (times[last] - times[first])
    choices = [s for s in ordered[1:-1] if abs(times[s] - mid) <= radius]
    if not choices:
        choices = ordered[1:-1]
    best = max(choices, key=lambda s: (area[s], -abs(times[s] - mid)))
    return [first, best, last]


def categorical(colors):
    """Use exactly one indexed color per class in both the image and key."""
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors)+1) - .5, len(colors))
    return cmap, norm


def draw(records, output, normal, neck=False, forecast=False):
    ink, muted, line = "#132f45", "#466378", "#cbd8df"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "axes.labelcolor": muted,
                         "axes.edgecolor": line, "axes.linewidth": .7,
                         "axes.facecolor": "#f6f8fa", "xtick.color": muted,
                         "ytick.color": muted, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "xtick.major.size": 3,
                         "ytick.major.size": 3})
    # Use the same physical window for every row.
    boxes = np.array([box for _, _, box, *_ in records])
    x0, x1 = boxes[:, 0].min(), boxes[:, 1].max()
    y0, y1 = boxes[:, 2].min(), boxes[:, 3].max()
    xmid, ymid = .5*(x0 + x1), .5*(y0 + y1)
    span_x = 1.08 * max(x1 - x0, (y1 - y0) / 1.15)
    span_y = max(1.08 * (y1 - y0), .22 * span_x)
    if neck:
        # The analytic waist is centred at the origin. Its shoulders extend
        # to y = ±1.5 µm and continue far beyond the axial window.
        xmid, ymid, span_x, span_y = 0., 0., 8., 4.
    panel = 4.
    row = panel * (span_y / span_x)
    gap, top = .20, 2.03
    bottom = top + len(records)*(row + gap) - gap
    width, height = 15., bottom + 1.15
    fig = plt.figure(figsize=(width, height), facecolor="white")
    left = (1.96, 6.36, 10.76)

    def axes(x, y, w, h):
        return fig.add_axes([x/width, 1-(y+h)/height, w/width, h/height])

    def label(x, y, text, size, color=ink, weight="normal", align="left"):
        fig.text(x/width, 1-y/height, text, ha=align, va="center",
                 fontsize=size, color=color, weight=weight)

    def rule(y):
        fig.add_artist(Line2D([.25/width, 1-.25/width], [1-y/height]*2,
                              color=line, lw=.85, transform=fig.transFigure))

    def key(x, names, palette):
        # Integer centres identify the same bins here and in each field.
        axis = axes(x, 1.31, panel, .16)
        axis.imshow(np.arange(len(names))[None, :], cmap=palette[0], norm=palette[1],
                    interpolation="none", aspect="auto", resample=False)
        axis.set_xticks(np.arange(len(names)))
        axis.set_xticklabels(names)
        axis.set_yticks([])
        axis.tick_params(length=0, pad=6)
        for spine in axis.spines.values():
            spine.set_visible(False)

    title = ("Predictive refinement of the tin sheet" if forecast else
             "Regridding a static analytic ligament at two resolutions" if neck
             else "Projected liquid geometry and mesh resolution")
    subtitle = "t = 0 µs" if neck else "Shared physical scale"
    label(.25, .36, title, 17, weight="bold")
    label(width-.25, .37, f"View along {normal}     /     {subtitle}", 11,
          color=muted, align="right")
    rule(.71)
    middle_title = "Predicted thinning (µm)" if forecast else "Geometric class"
    for start, title in zip(left, ("Liquid thickness (µm)", middle_title,
                                   "Actual AMR level")):
        label(start + panel/2, 1., title, 12, weight="bold", align="center")

    colors = LinearSegmentedColormap.from_list(
        "liquid", ["#c6eee7", "#6cc7bd", "#249d9e", "#1e6c87", "#13324f"])
    hmax = max(h.max() for _, _, _, h, _, _ in records)
    thickness = colors, Normalize(0., hmax)

    def color_scale(start, colors, norm):
        scale = matplotlib.cm.ScalarMappable(norm=norm, cmap=colors)
        cb = fig.colorbar(scale, cax=axes(start, 1.31, panel, .16),
                          orientation="horizontal", ticks=np.linspace(0, norm.vmax, 5),
                          format=FuncFormatter(lambda v, _: f"{v:.3g}"))
        cb.ax.tick_params(length=2.5, pad=3)
        cb.outline.set_visible(False)

    color_scale(left[0], *thickness)
    if forecast:
        peak = max(delta.max() for _, _, _, _, delta, _ in records)
        middle = (LinearSegmentedColormap.from_list(
            "thinning", ["#fff3d7", "#fac36a", "#e47339", "#a82050", "#501638"]),
            Normalize(0., peak or 1.))
        color_scale(left[1], *middle)
    else:
        names = ["Other", "Sheet", "Rim", "Ligament"]
        palette = ["#b6c5d1", "#118a88", "#ee9a28", "#943968"]
        if neck or any((kind == 4).any() for _, _, _, _, kind, _ in records):
            names.append("Neck")
            palette.append("#255dcc")
        middle = categorical(palette)
        key(left[1], names, middle)
    levels = np.unique(np.concatenate([np.unique(level[h > 0])
                                      for _, _, _, h, _, level in records]))
    shades = LinearSegmentedColormap.from_list(
        "refinement", ["#bfddec", "#629bce", "#48519a", "#31174d"])
    positions = np.linspace(0., 1., len(levels)) if len(levels) > 1 else [.55]
    if neck:
        # One shared scale so a change from L4 to L5 is unambiguous.
        colors = np.array(["#dcebf2", "#bfddec", "#81b6d2",
                           "#4386b3", "#363773", "#c34821"])
        refinement = categorical(colors[levels])
    else:
        refinement = categorical(shades(positions))
    key(left[2], [f"L{n}" for n in levels], refinement)

    for index, (step, time, box, h, kind, level) in enumerate(records):
        y = top + (row + gap)*index
        if neck:
            resolution = level[kind == 4].max()
            pitch_nm = 1.e3 * (box[1] - box[0]) / h.shape[1]
            heading, detail = f"L{resolution} neck", f"Δx = {pitch_nm:.4g} nm"
        else:
            heading, detail = f"{time:.5g} µs", f"Step {step}"
        label(.24, y + row/2 - .13, heading, 11, weight="bold")
        label(.24, y + row/2 + .13, detail, 9.5, color=muted)
        fields = (h, kind, np.searchsorted(levels, level))
        for col, (field, palette) in enumerate(zip(fields, (thickness, middle, refinement))):
            ax = axes(left[col], y, panel, row)
            ax.imshow(np.ma.masked_where(h == 0, field), origin="lower", extent=box,
                      cmap=palette[0], norm=palette[1], interpolation="none",
                      resample=False, aspect="equal")
            ax.set_xlim(xmid - span_x/2, xmid + span_x/2)
            ax.set_ylim(ymid - span_y/2, ymid + span_y/2)
            if neck:
                ax.set_xticks([-4, -2, 0, 2, 4])
                ax.set_yticks([-2, -1, 0, 1, 2])
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=max(2, int(row*1.4))))
            if col == 0:
                ax.set_ylabel(f"{PLANE[normal][1]} (µm)")
            else:
                ax.tick_params(left=False, labelleft=False)
            if index == len(records) - 1:
                ax.set_xlabel(f"{PLANE[normal][0]} (µm)")
            else:
                ax.tick_params(bottom=False, labelbottom=False)

    rule(bottom+.64)
    note = ("Predicted loss uses the last time step times the regrid interval. "
            "The right column shows the occupied level before the next mesh update."
            if forecast else
            "Both rows show the same 1 µm waist between 3 µm square shoulders. "
            "The refinement criterion changes from 24 to 48 cells across the neck."
            if neck else
            "Each layer reports its coarsest occupied level. Overlapping layers "
            "use total thickness, the highest reported level and the highest class code.")
    label(.25, bottom+.90, note, 10, color=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=128, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, help="Case directory or geometry CSV file")
    parser.add_argument("output", type=Path)
    parser.add_argument("--axis", choices=PLANE, default="z", help="Match amr.geometry.axis")
    parser.add_argument("--forecast", action="store_true",
                        help="Plot the predicted decrease in thickness over a regrid interval")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--steps", nargs="+", type=int, help="Explicit saved step numbers")
    selection.add_argument("--neck", action="store_true",
                           help="Compare the static L4 and L5 states in HELIOSK_NECK_CSV")
    args = parser.parse_args()
    if args.neck and (args.axis != "z" or args.forecast):
        parser.error("--neck requires the static z projection without a forecast")
    path = args.case_dir if args.case_dir.is_file() else args.case_dir / "geometry.csv"
    chosen = {1, 2} if args.neck else set(args.steps or select(path, args.axis))
    data = [(step, time, *project(rows))
            for step, time, rows in frames(path, args.axis, chosen, args.forecast)]
    if not data or len(data) != len(chosen) or chosen != {r[0] for r in data}:
        raise ValueError(f"Missing or duplicated steps in {path} for selection {sorted(chosen)}")
    if args.neck:
        for step, time, _, _, kind, level in data:
            if (time != 0 or not (kind == 4).any() or level.max() != step + 3
                    or level[kind == 4].max() != step + 3):
                raise ValueError(f"Expected a static L{step+3} neck at step {step}")
    draw(sorted(data, key=lambda record: record[0]), args.output, args.axis,
         args.neck, args.forecast)
