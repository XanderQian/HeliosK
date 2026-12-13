"""Collate verified CSVs and plot the mesh and time-step comparisons."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from grid_study import ROOT, cases


def fragment_check(folder, name, end_step):
    """Use a common physical cutoff across grids, retaining tiny fragments."""
    table = np.genfromtxt(folder / "fragments.csv", names=True, delimiter=",")
    thread = name.startswith("thread")
    cutoff = 8. if thread else 32.
    beyond_main = table[table["fragment"] > (2 if thread else 1)]
    last = beyond_main[beyond_main["step"] == end_step]
    diameters = 2.e6*last["equivalent_radius"]
    metrics = dict(cutoff_um=cutoff, last_extra_count=len(last),
                   last_largest_extra_um=diameters.max(initial=0.),
                   last_extra_above_cutoff=np.count_nonzero(diameters >= cutoff))
    if thread:
        profiles = np.genfromtxt(folder / "profiles.csv", names=True, delimiter=",")
        for percent in (75, 50, 25):
            # In each wavelength there exists a slab with no cell at or
            # above this C threshold. This is a sufficient barrier only.
            gap = profiles["barrier_max_c"] < percent/100
            metrics[f"gap_{percent}_us"] = profiles["time_us"][gap][0] if gap.any() else None
    return metrics


def collect(work, out, field):
    rows = []
    for name, *_ in cases(include_controls=True):
        if name in ("rim128seed", "sheet96sync") and not (work / name / f"{field}.csv").exists():
            continue
        with (work / name / f"{field}.csv").open() as stream:
            for row in csv.DictReader(stream):
                if field == "checks":
                    row.update(fragment_check(work / name, name, int(row["steps"])))
                rows.append(row)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (out / f"grid_{field}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def series(out, field):
    tab = np.genfromtxt(out / f"grid_{field}.csv", names=True, delimiter=",",
                        dtype=None, encoding="utf-8")
    return {key: tab[tab["case"] == key] for key in np.unique(tab["case"])}


def style():
    fonts = {t.name for t in font_manager.fontManager.ttflist}
    family = next((f for f in ("Hiragino Sans GB", "Heiti TC", "Noto Sans CJK SC",
                                "Microsoft YaHei", "SimHei", "AR PL UMing CN",
                                "AR PL UKai CN") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family": ["DejaVu Sans", family], "font.size": 9,
                         "text.color": "#142f44", "axes.labelcolor": "#142f44",
                         "xtick.color": "#4a6579", "ytick.color": "#4a6579",
                         "axes.edgecolor": "#d1dce0", "axes.spines.right": False,
                         "axes.spines.top": False, "legend.frameon": False,
                         "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": "#e1e9ec", "grid.linewidth": .7})


def make_pair():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.52))
    fig.subplots_adjust(left=.085, bottom=.2, right=.97, top=.76, wspace=.32)
    return fig, axes


def save(fig, path):
    fig.savefig(path, dpi=210, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def rim_thresholds(work, out, binary):
    """Measure contour sensitivity on the same projected fields as the radius."""
    from sheet_profile import _edge, _projection

    rows = []
    for name in ("rim96quiet", "rim96seed", "rim128seed"):
        folder = work / name
        with (folder / "profiles.csv").open() as stream:
            for frame in csv.DictReader(stream):
                step = int(frame["step"])
                path = folder / f"plt{step:05d}.silo"
                _, peak, _, (x, y), dx, *_ = _projection(binary, path)
                for threshold in (.25, .5, .75):
                    edge = _edge(peak, x, y, dx, threshold)
                    if threshold == .5 and any(
                            abs(value - float(frame[key])) > 1.e-9 for key, value in edge.items()):
                        raise ValueError(f"Inconsistent projected contour in {path}")
                    rows.append(dict(case=name, step=step, time_us=frame["time_us"],
                                     threshold=threshold, **edge))
    with (out / "rim_thresholds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sections(work, out, binary):
    """Plot the fine-mesh flow fields, with liquid volume on a common scale."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from sections import section
    from sheet_profile import _projection

    colors = LinearSegmentedColormap.from_list(
        "liquid", ["#f5f8fa", "#93d6d1", "#208b91", "#13394f"])
    fig = plt.figure(figsize=(10., 6.5))
    fig.text(.055, .955, "A   周期液丝    /    中面液相体积分数    ·    Δ = 0.5 µm", size=12)
    fig.text(.055, .66, "B   完整锡滴    /    沿光轴积分的投影厚度    ·    Δ = 2 µm", size=12)
    for row, (case, times) in enumerate((("thread160", (2.1, 2.7, 3.6)),
                                         ("rim128seed", (.9, 1.2, 1.5)))):
        folder = work / case
        table = np.genfromtxt(folder / "profiles.csv", names=True, delimiter=",",
                              dtype=None, encoding="utf-8")
        for col, t in enumerate(times):
            step = int(table["step"][np.isclose(table["time_us"], t, atol=1.e-10)].item())
            ax = fig.add_axes([.06 + .301*col, (.746, .14)[row], .260, (.12, .4)[row]])
            ax.grid(False)
            if row == 0:
                polygons, fraction = section(binary, folder, step, "z")
                artist = PolyCollection(polygons, array=fraction, cmap=colors,
                                        norm=Normalize(0., 1.), linewidths=0,
                                        antialiased=False, rasterized=True)
                ax.add_collection(artist)
                ax.set(xlim=(-40, 40), ylim=(-12, 12), aspect="equal",
                       xticks=[-40, -20, 0, 20, 40], yticks=[-10, 0, 10])
            else:
                h, _, _, (x,y), *_ = _projection(binary, folder / f"plt{step:05d}.silo")
                artist = ax.imshow(h.T, extent=[x[0], x[-1], y[0], y[-1]], origin="lower",
                                   interpolation="none", cmap=colors, vmin=0, vmax=30)
                ax.set(xlim=(-110, 110), ylim=(-110, 110),
                       xticks=[-100, -50, 0, 50, 100], yticks=[-100, -50, 0, 50, 100])
                ax.set_xlabel("x (µm)")
            ax.set_title(f"{t:.2f} µs", fontsize=10, pad=6)
            if not col:
                ax.set_ylabel("y (µm)")
            ax.tick_params(length=2, labelsize=8)
        bar = fig.colorbar(artist, cax=fig.add_axes([.943, (.746, .14)[row], .011, (.12, .4)[row]]))
        bar.ax.set_title(("C", "µm")[row], fontsize=9)
        bar.ax.tick_params(length=2, labelsize=8)
    fig.text(.055, .023, "坐标单位为 µm。上排左右边界周期相连。两排采用独立初值，时间轴不同。", size=9)
    save(fig, out / "grid_shapes.png")


def curves(out):
    p = series(out, "profiles")
    checks = series(out, "checks")
    colors = ("#c66b35", "#3464a4", "#006d70", "#71558c")
    markers = ("o", "^", "s", "x")
    fig, (a, b) = make_pair()
    half = "sheet96sync" if "sheet96sync" in p else "sheet96half"
    for i, n in enumerate(("sheet64", "sheet96", "sheet128", half)):
        row = p[n]
        label = ("4 µm", "2.67 µm", "2 µm", "2.67 µm · 半步")[i]
        a.plot(row["time_us"], row["h_mid_um"], color=colors[i], label=label,
               marker=markers[i], ms=4.8, mfc="white", ls="--" if i == 3 else "-")
        b.plot(row["time_us"], row["edge4_um"], color=colors[i], marker=markers[i],
               ms=4.8, mfc="white", ls="--" if i == 3 else "-")
    for ax in (a, b):
        ax.set(xticks=[0,.15,.3,.45,.6,.75,.9], xlabel="时间 (µs)")
    a.set_ylabel("中段投影厚度 (µm)")
    b.set(ylim=(0, None), ylabel="液缘四阶幅值 (µm)")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(.5, .97))
    save(fig, out / "grid_sheet.png")

    fig, (a, b) = make_pair()
    for i, n in enumerate(("thread80", "thread120", "thread160", "thread120half")):
        row = p[n]
        check = checks[n][0]
        label = ("1 µm", "0.667 µm", "0.5 µm", "0.667 µm · 半步")[i]
        a.plot(row["time_us"], row["d_min_um"], color=colors[i], marker=markers[i],
               label=label, ms=3, mfc="white", ls="--" if i == 3 else "-")
        lo, hi = check["last_joined_10_us"], check["first_split_10_us"]
        t = (lo+hi)/2
        b.errorbar(t, 3-i, xerr=(hi-lo)/2, color=colors[i], marker=markers[i], ms=5, capsize=5)
        b.annotate(f"{lo:.4f} – {hi:.4f}", xy=(t,3-i), xytext=(0,10),
                   textcoords="offset points", ha="center", fontsize=8.5)
    a.set(xlabel="时间 (µs)", ylabel="最小等效截面直径 (µm)", ylim=(-.08, 5.05),
          xticks=[0,.6,1.2,1.8,2.4,3,3.6])
    b.set(yticks=[3,2,1,0], yticklabels=["粗", "中", "细", "中 · 半步"], ylim=(-.45,3.65),
          xlabel="两主体分离时间窗 (µs)")
    b.margins(x=.38)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(.5, .97))
    save(fig, out / "grid_thread.png")

    fig, (a, b) = make_pair()
    for i, name in enumerate(("rim96quiet", "rim96seed", "rim128seed")):
        if name not in p:
            continue
        row = p[name]
        for mode, line in ((4, "-"), (6, "--")):
            label = ("0% · 2.67 µm", "1% · 2.67 µm", "1% · 2 µm")[i] + f" · m={mode}"
            a.plot(row["time_us"], row[f"edge{mode}_um"], color=colors[i],
                   label=label, ls=line, marker=markers[i], ms=4, mfc="white")
        b.plot(row["time_us"], row["min_layer_cells"], color=colors[i],
               marker=markers[i], ms=6 if i == 0 else 4, mfc="white")
    b.axhline(6, color="#b45123", lw=1.2, ls=":")
    b.text(.06, 6.6, "6 格", color="#b45123")
    for ax in (a, b):
        ax.set(xticks=np.arange(0, 1.51, .3), xlabel="时间 (µs)", ylim=(0,None))
    a.set_ylabel("液缘幅值 (µm)")
    b.set_ylabel("采样区最小投影厚度 / Δ")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.5,1.01))
    save(fig, out / "grid_rim.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collect", type=Path, help="Folder containing the measured cases")
    parser.add_argument("--sections", type=Path, help="Folder with fine-grid Silo outputs")
    parser.add_argument("--thresholds", type=Path, help="Folder with the three rim Silo series")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/ins-vof/extract_vof_slice")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.collect:
        for data in ("profiles", "checks"):
            collect(args.collect, args.directory, data)
    style()
    if args.sections:
        sections(args.sections, args.directory, args.binary)
    if args.thresholds:
        rim_thresholds(args.thresholds, args.directory, args.binary)
    if args.collect or not (args.sections or args.thresholds):
        curves(args.directory)
