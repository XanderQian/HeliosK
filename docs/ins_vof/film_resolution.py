"""Measure sheet resolution from nonperiodic z projections of ins_vof cases.

python film_resolution.py OUT --case L4 RUN_A 1.6e-5 --case L3 RUN_B 1.6e-5

Each RUN contains geometry.csv and history.csv. The third argument to --case
is the root pitch in metres. Use --live while the solver is still writing.
The CSV contains fractions from 0 to 1; NaN means a region was absent.
Each region uses its own area and volume as denominators. All and the five
geometry tags count separate layers separately even if their projections
overlap. Main and interior exclude ambiguous stacked layers. The footprint
of the main component uses the same wet criterion as rim_instability.py.
"""
import argparse
import csv
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

from rim_instability import components, project


TAGS = ("bulk", "film", "rim", "ligament", "neck")
MEASURES = ("level_min", "level_max", "dx_max_m", "h_min_m", "h_p10_m", "h_p50_m",
            "cells_min", "cells_p10", "cells_p50", "area_lt2", "volume_lt2",
            "area_lt4", "volume_lt4", "area_lt6", "volume_lt6",
            "area_lt8", "volume_lt8", "area_lt10", "volume_lt10",
            "area_L4_plus", "volume_L4_plus",
            "area_fine", "volume_fine", "area_pending")


def percentiles(values, area):
    """Minimum, 10th percentile and median from the area-weighted CDF."""
    idx = np.argsort(values)
    cdf = np.cumsum(area[idx])
    return values[idx[np.searchsorted(cdf, cdf[-1] * np.array([0., .1, .5]))]]


def measure(rows, base_dx, fine_dx):
    """Work on native layer sections. Rasterization only selects components."""
    x, y, pitch, h, kind, level, target = rows.T
    if (not np.isfinite(rows).all() or (pitch <= 0).any() or (h <= 0).any()
            or (kind < 0).any() or (kind >= len(TAGS)).any()
            or np.any(rows[:, 4:] != np.floor(rows[:, 4:])) or (rows[:, 5:] < 0).any()):
        raise ValueError("Invalid geometry columns")
    # A coarse layer may be partitioned by a finer layer on another z interval.
    # In that case dx from geometry.csv measures area, not axial resolution.
    width = base_dx * np.exp2(-level)
    cells = h / width
    xp, yp, heights, tags, widths, pixel = project(rows[:, :6], base_dx)
    labels = components(heights > .05 * widths)
    mass = np.bincount(labels.ravel(), weights=heights.ravel())
    i = np.floor((x - xp[0])/pixel + .5).astype(int)
    j = np.floor((y - yp[0])/pixel + .5).astype(int)
    stacked = tags[j, i] < 0
    main = np.zeros(len(x), dtype=bool)
    interior = main.copy()
    if len(mass) > 1:
        main = (labels[j, i] == 1 + np.argmax(mass[1:])) & ~stacked
    area = pitch**2
    volume = h * area
    if main.any():
        weights = volume[main]
        cx = np.average(x[main], weights=weights)
        cy = np.average(y[main], weights=weights)
        radius = np.sqrt(area[main].sum() / np.pi)
        interior = main & (np.hypot(x-cx, y-cy) <= .8 * radius)

    regions = {"all": np.ones(len(x), dtype=bool), "main": main, "interior": interior,
               "tails": cells <= .05, "overlap": stacked}
    regions.update({name: kind == code for code, name in enumerate(TAGS)})
    for name, mask in regions.items():
        a, v = area[mask], volume[mask]
        result = dict(region=name, sections=len(a), area_m2=a.sum(), volume_m3=v.sum())
        if not len(a):
            result.update(dict.fromkeys(MEASURES, np.nan))
            yield result
            continue
        lev = level[mask]
        dx = width[mask]
        n = cells[mask]
        stats = [lev.min(), lev.max(), dx.max(), *percentiles(h[mask], a), *percentiles(n, a)]
        for select in (n < 2, n < 4, n < 6, n < 8, n < 10,
                       lev >= 4, dx <= fine_dx * (1 + 1.e-12)):
            stats.extend((a[select].sum()/result["area_m2"], v[select].sum()/result["volume_m3"]))
        stats.append(a[target[mask] > lev].sum()/result["area_m2"])
        result.update(zip(MEASURES, stats))
        yield result


def frames(folder, live):
    """Check each projection against the independent liquid volume integral."""
    with (folder / "history.csv").open() as stream:
        log = {int(r["step"]): (float(r["time"]), float(r["liquid_volume"]))
               for r in csv.DictReader(line for line in stream if not live or line.endswith("\n"))}
    with (folder / "geometry.csv").open() as stream:
        fields = next(csv.reader(stream))
        if fields[0] != "step":
            raise ValueError("Expected step as the first geometry column")
        cols = [fields.index(key) for key in
                ("time", "x", "y", "dx", "thickness", "kind", "level", "target")]
        lines = (line for line in stream if not live or line.endswith("\n"))
        groups = groupby(lines, key=lambda line: int(line.partition(",")[0]))
        previous = -1.
        for step, group in groups:
            data = np.loadtxt(group, delimiter=",", usecols=cols, ndmin=2)
            time = data[0, 0]
            if time <= previous or np.any(data[:, 0] != time):
                raise ValueError(f"Inconsistent geometry times at step {step}")
            previous = time
            volume = np.sum(data[:, 3]**2 * data[:, 4])
            t, total = log.get(step, (np.nan, np.nan))
            if not (np.isclose(time, t, rtol=1.e-12, atol=0) and
                    np.isclose(volume, total, rtol=1.e-7, atol=0)):
                if live and next(groups, None) is None and (step not in log or volume < total):
                    print(f"Skipping unfinished step {step} in {folder}", file=sys.stderr)
                    break
                raise ValueError(f"Time or liquid volume mismatch in {folder} at step {step}")
            yield step, time, data[:, 1:]


def draw(runs, fine_dx, output):
    """Compare observed frames in physical time without extrapolation."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, muted, line = "#142f44", "#476377", "#d2e0e6"
    colors = ("#007e7c", "#b75b19", "#6555aa", "#276a9e")
    styles = ("-", "--", "-.", ":")
    markers = ("o", "s", "^", "D")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "axes.labelcolor": muted,
                         "axes.edgecolor": line, "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.1), sharex=True)
    fig.subplots_adjust(left=.065, right=.976, top=.796, bottom=.15, hspace=.36, wspace=.26)
    fig.text(.036, .936, "Resolution of the expanding tin sheet", fontsize=19, weight="bold")
    fig.text(.037, .887, "H is the axial liquid thickness. Δ is the coarsest grid spacing through each layer.",
             color=muted, fontsize=11)
    handles = [Line2D([], [], color=colors[i], ls=styles[i], marker=markers[i],
                      lw=2, ms=5, label=name) for i, name in enumerate(runs)]
    fig.legend(handles=handles, frameon=False, loc="upper right", ncol=len(runs),
               bbox_to_anchor=(.981, .976), columnspacing=1.15)
    panels = (("main", "area_lt2", "Main sheet area below 2Δ"),
              ("main", "volume_lt2", "Main sheet volume below 2Δ"),
              ("main", "area_lt4", "Main sheet area below 4Δ"),
              ("interior", "cells_p10", "Interior 10th percentile of H / Δ"),
              ("film", "area_fine", f"Film area at Δ ≤ {fine_dx*1.e6:g} µm"),
              ("rim", "area_fine", f"Rim area at Δ ≤ {fine_dx*1.e6:g} µm"))
    end = max(run[-1]["time"] for run in runs.values()) * 1.e6
    for index, (ax, (region, metric, title)) in enumerate(zip(axes.flat, panels)):
        fraction = metric != "cells_p10"
        ax.set_title(title, loc="left", fontsize=11.4, weight="bold", pad=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=line, alpha=.72, linewidth=.7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=3, labelsize=9)
        ax.set_xlim(-.018 * end, 1.018 * end) if end > 0 else ax.set_xlim(-.01, .01)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        if index >= 3:
            ax.set_xlabel("Time (µs)")
        ax.set_ylabel("Fraction (%)" if fraction else "Cells")
        if fraction:
            ax.set_ylim(-4, 104)
            ax.set_yticks(np.arange(0, 101, 20))
        else:
            ax.axhline(2, color=muted, ls=":", lw=1)
        visible = False
        for k, run in enumerate(runs.values()):
            rows = [r for r in run if r["region"] == region]
            time = np.array([r["time"] for r in rows])*1.e6
            y = np.array([r[metric] for r in rows]) * (100 if fraction else 1)
            valid = np.isfinite(y)
            if not valid.any():
                continue
            visible = True
            marks = (np.arange(len(y)) % max(1, len(y)//12) == 0)
            marks |= ~np.r_[False, valid[:-1]] | ~np.r_[valid[1:], False]
            ax.plot(time, y, color=colors[k], ls=styles[k], lw=1.9, marker=markers[k],
                    markevery=np.flatnonzero(marks & valid).tolist(), ms=4.6,
                    mfc="white" if k else colors[k], mew=1.1)
        if not visible:
            ax.text(.5, .5, f"No {region} samples", transform=ax.transAxes,
                    ha="center", va="center", color=muted)
    fig.text(.037, .045, "Interior uses the inner 80% of the equivalent sheet radius. "
             "Film and rim use the solver's geometry tags. Gaps indicate missing samples.",
             color=muted)
    fig.savefig(output / "film_resolution.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", action="append", required=True, nargs=3,
                        metavar=("LABEL", "RUN", "ROOT_DX_M"))
    parser.add_argument("--fine-dx", type=float, default=1.e-6, help="Absolute fine spacing in metres")
    parser.add_argument("--max-time", type=float, default=np.inf, help="Last included time in seconds")
    parser.add_argument("--live", action="store_true", help="Ignore an incomplete final frame")
    args = parser.parse_args()
    if not np.isfinite(args.fine_dx) or args.fine_dx <= 0 or not args.max_time >= 0:
        parser.error("Invalid fine spacing or time limit")
    runs = {}
    for name, folder, root in args.case:
        base = float(root)
        if not np.isfinite(base) or base <= 0 or name in runs or len(runs) >= 4:
            parser.error("Supply up to four distinct case labels with positive root pitches")
        records = []
        for step, time, rows in frames(Path(folder), args.live):
            if time > args.max_time:
                break
            for item in measure(rows, base, args.fine_dx):
                records.append(dict(case=name, step=step, time=time, base_dx_m=base,
                                    fine_dx_m=args.fine_dx, **item))
        if not records:
            parser.error(f"No complete frames for {name}")
        runs[name] = records
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "film_resolution.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        for run in runs.values():
            writer.writerows(run)
    draw(runs, args.fine_dx, args.output)


if __name__ == "__main__":
    main()
