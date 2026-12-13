"""Plot the surface loading and three snapshots of the 67 µm tin drop.

python docs/ins_vof/laser_figures.py CASE_DIR OUTPUT_DIR --binary /path/to/extract_vof_slice
"""

import argparse
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import yaml

from sheet_profile import _projection


INK = "#122e43"
MUTED = "#496578"
SEA = "#006d72"
RULE = "#cbd9de"
RADIUS = 33.5


def style():
    fonts = {t.name for t in font_manager.fontManager.ttflist}
    family = next((f for f in ("Hiragino Sans GB", "Heiti TC", "Noto Sans CJK SC",
                                "Microsoft YaHei", "SimHei", "AR PL UMing CN",
                                "AR PL UKai CN") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family": ["DejaVu Sans", family], "font.size": 11,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "axes.edgecolor": RULE, "axes.linewidth": .8,
                         "axes.facecolor": "#f7fafb", "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "axes.labelsize": 10.5,
                         "xtick.major.size": 3, "ytick.major.size": 3})


def loading(folder):
    """Orthographically project the illuminated hemisphere, preserving each bin."""
    tab = np.atleast_1d(np.genfromtxt(folder / "laser_surface.csv", delimiter=",",
                                      names=True))
    first = np.flatnonzero(np.r_[True, np.abs(np.diff(tab["nz"])) > 1.e-11])
    if len(first) < 2 or not np.all(np.diff(np.r_[first, len(tab)]) == first[1]):
        raise ValueError("Expected uniform azimuthal sampling on each latitude")
    bins = tab.reshape(len(first), -1)
    mu = bins["nz"][:, 0]
    dmu = mu[1] - mu[0]
    bounds = np.r_[mu[0] - dmu / 2, mu + dmu / 2]
    if (dmu <= 0 or not np.allclose(np.diff(mu), dmu) or
            abs(bounds[0] + 1) > 1.e-8 or bounds[-1] < -1.e-8):
        raise ValueError("The surface must cover the hemisphere facing the beam")
    # A bin crossing the equator contributes only its front half to the image.
    n = int(np.searchsorted(bounds, -1.e-10))
    bounds = bounds[:n+1].copy()
    bounds[0], bounds[-1] = -1., 0.
    theta = np.arctan2(bins["ny"][0, 0], bins["nx"][0, 0])
    phi = theta + (np.arange(bins.shape[1] + 1) - .5) * (2*np.pi / bins.shape[1])
    r = RADIUS * np.sqrt(1 - bounds[:, None]**2)
    # Values remain per unit true surface area, even in the foreshortened rim.
    return (r * np.cos(phi), r * np.sin(phi),
            bins["absorbed_J_m2"][:n] * 1.e-4, bins["projected_Pa_s"][:n])


def meridian(binary, path):
    """Read the cell containing y = 0 on the positive side of a shared face."""
    raw = subprocess.check_output([binary, path, "--cells"])
    blocks = np.frombuffer(raw, dtype="=f8").reshape(-1, 27 + 8 * 512)
    faces = blocks[:, :27].reshape(-1, 3, 9) * 1.e6
    values = blocks[:, 27:].reshape(-1, 8, 8, 8, 8).transpose(0, 1, 4, 3, 2)
    y = faces[:, 1, :]
    tol = 32 * np.finfo(float).eps * np.abs(y).max()
    layer = (y[:, :-1] <= tol) & (y[:, 1:] > tol)
    b, i, j, k = np.nonzero(layer[:, None, :, None] & (values[:, 0] > 0))
    if not len(b):
        raise ValueError(f"No liquid on the central section of {path}")
    x0, x1 = faces[b, 0, i], faces[b, 0, i+1]
    z0, z1 = faces[b, 2, k], faces[b, 2, k+1]
    corners = np.column_stack((x0, z0, x1, z0, x1, z1, x0, z1)).reshape(-1, 4, 2)
    speed = np.sqrt(sum(values[b, d, i, j, k]**2 for d in (3, 4, 5)))
    return corners, values[b, 0, i, j, k], speed


def snapshots(folder, binary):
    """Use the saved time closest to half the elapsed time, not half the steps."""
    hist = np.atleast_1d(np.genfromtxt(folder / "history.csv", names=True, delimiter=","))
    times = {int(row["step"]): row for row in hist}
    files = sorted((int(p.stem[3:]), p) for p in folder.glob("plt*.silo")
                   if p.stem[3:].isdigit())
    if len(files) < 3 or files[0][0] != 0 or files[-1][0] != int(hist["step"][-1]):
        raise ValueError("Need initial, intermediate and final Silo files")
    end = times[files[-1][0]]["time"]
    middle = min(files[1:-1], key=lambda pair: abs(times[pair[0]]["time"] - end/2))
    if not 0 < times[middle[0]]["time"] < end * (1 - 1.e-10):
        raise ValueError("No distinct intermediate time in the plot series")
    frames = []
    for step, path in (files[0], middle, files[-1]):
        h, _, _, (x, y), dx, vol, _ = _projection(binary, path)
        row = times[step]
        if abs(vol * 1.e-18 / row["liquid_volume"] - 1) > 1.e-9:
            raise ValueError(f"Projected volume disagrees with history in {path}")
        frames.append((row["time"] * 1.e6, h, x, y, dx, meridian(binary, path)))
    return frames


def limits(frames):
    """Use one physical scale and retain every nonzero projected column."""
    front = side = RADIUS
    for _, h, x, y, _, (poly, _, _) in frames:
        i, j = np.nonzero(h > 0)
        front = max(front, -x[i.min()], x[i.max()+1], -y[j.min()], y[j.max()+1])
        side = max(side, np.abs(poly[:, :, 1]).max())
    return 5 * np.ceil(1.07 * front / 5), 5 * np.ceil(1.07 * side / 5)


def figure(folder, out, binary, source):
    case = yaml.safe_load(source.read_text())
    config = case["laser"]
    beam, = config["beams"]
    pulse, = config["pulses"]
    lens = np.array(beam["lens_position"])
    target = np.array(beam["target_position"])
    if (abs(case["droplet"]["radius"] * 1.e6 - RADIUS) > 1.e-8 or
            any(case["droplet"]["center"]) or target[2] <= lens[2] or
            np.any(target[:2] != lens[:2]) or case["amr"]["block_cells"] != [8]*3):
        raise ValueError("Expected a centred 67 µm target, +z beam and cubic 8³ blocks")
    optical_surface = "PLIC" if config.get("surface") == "plic" else "解析球面"
    xsurf, ysurf, absorbed, impulse = loading(folder)
    balance = np.atleast_1d(np.genfromtxt(folder / "laser_balance.csv", names=True,
                                         delimiter=","))[-1]
    frames = snapshots(folder, binary)
    xlim, zlim = limits(frames)
    poly, c, speed = frames[0][-1]
    inside = c >= .5
    width, panel = 14.25, 3.54
    left = (.83, 5.27, 9.71)
    side = panel * zlim / xlim
    height = 12.47 + side + 1.18
    fig = plt.figure(figsize=(width, height), facecolor="white")

    # Physical dimensions keep the plot scales and lettering fixed even when
    # the aspect ratio of the last row changes with the final spread.
    def axes(x, top, w, h):
        return fig.add_axes((x/width, 1-(top+h)/height, w/width, h/height))

    def label(x, top, text, size, color=INK, align="left", weight="normal"):
        fig.text(x/width, 1-top/height, text, ha=align, va="center", fontsize=size,
                 color=color, weight=weight)

    def line(top):
        fig.add_artist(Line2D([.45/width, 1-.45/width], [1-top/height]*2,
                              transform=fig.transFigure, lw=.9, color=RULE))

    def bar(artist, x, top, w, h, horizontal=False):
        lo, hi = artist.get_clim()
        cb = fig.colorbar(artist, cax=axes(x, top, w, h), ticks=np.linspace(lo, hi, 5),
                          orientation="horizontal" if horizontal else "vertical",
                          format=FuncFormatter(lambda v, _: f"{v:.3g}"))
        cb.ax.tick_params(labelsize=9.5, length=2.5, pad=4)
        cb.outline.set_visible(False)

    def mapped(ax, a, b, ylabel):
        ax.set(xlim=(-a, a), ylim=(-b, b), aspect="equal", ylabel=ylabel + " (µm)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5 if a == b else 3, integer=True))
        ax.tick_params(pad=3)

    label(.47, .45, "激光冲量驱动的锡滴展平", 21, weight="bold")
    label(.48, .92, f"直径 67 µm   ·   {balance['input_J']*1.e3:.3g} mJ   ·   "
          f"{beam['wavelength']*1.e9:.4g} nm   ·   {pulse['fwhm']*1.e9:.3g} ns FWHM"
          f"   ·   +z 入射   ·   {optical_surface}", 11.5, MUTED)
    label(width-.46, .48, f"吸收能量  {balance['absorbed_J']*1.e3:.3g} mJ      "
          f"轴向推进速度  {balance['uz_m_s']:.3g} m/s", 12.5, SEA, "right")
    label(width-.46, .92, "吸收率与反冲系数采用示例值", 11, MUTED, "right")
    line(1.24)

    names = ("A    单位面积吸收能量", "B    反冲压力冲量", "C    初始随动速率")
    notes = ("迎光面正投影    ·    J/cm²",
             f"球谐展开至 {case['droplet']['degree']} 阶    ·    Pa s",
             r"$t=0^{+}$    ·    $y=0^{+}$    ·    $C \geq 0.5$    ·    m/s")
    palettes = (["#fff4d0", "#fac16a", "#eb7a35", "#bd352c", "#641633"],
                ["#f5f1ff", "#c5b8ec", "#9276c4", "#604799", "#30214e"],
                ["#e5f5f4", "#82d5ca", "#26a7ad", "#23629a", "#162c5b"])
    for j, start in enumerate(left):
        label(start, 1.63, names[j], 14, weight="bold")
        label(start, 1.96, notes[j], 10.5, MUTED)
        ax = axes(start, 2.18, panel, panel)
        mapped(ax, 40, 40, "y" if j < 2 else "z")
        ax.set_xlabel("x (µm)")
        cmap = LinearSegmentedColormap.from_list("pulse", palettes[j])
        field = (absorbed, impulse, speed[inside])[j]
        if not len(field) or not np.isfinite(field).all() or field.max() <= 0:
            raise ValueError(f"Invalid loading or speed field in {names[j]}")
        norm = Normalize(min(0., field.min()), field.max())
        if j < 2:
            artist = ax.pcolormesh(xsurf, ysurf, field, shading="flat", cmap=cmap,
                                   norm=norm, edgecolors="none", antialiased=False)
            ax.add_patch(plt.Circle((0, 0), RADIUS, fill=False, ec="#8293a3", lw=.6))
        else:
            artist = PolyCollection(poly[inside], array=field, cmap=cmap, norm=norm,
                                    linewidths=0, antialiased=False)
            ax.add_collection(artist)
        bar(artist, start, 6.37, panel, .13, horizontal=True)

    line(6.98)
    label(.47, 7.34, "D    沿光轴的液相投影厚度    h = ∫ C dz    (µm)",
          14, weight="bold")
    label(width-.46, 7.34, "正视与侧视按列对应同一时刻", 11, MUTED, "right")
    label(.47, 12.13, "E    中截面液相体积分数    C    ·    y = 0⁺",
          14, weight="bold")
    thickness = LinearSegmentedColormap.from_list(
        "thickness", [(0., "#f7fafb"), (.12, "#a1ded7"), (.32, "#35aaa9"),
                      (.64, "#146d87"), (1., "#112f51")])
    liquid = LinearSegmentedColormap.from_list("liquid", ["#f7fafb", "#66b9c3", "#144969"])
    top = 5 * np.ceil(max(f[1].max() for f in frames) / 5)
    for start, (t, h, x, y, dx, (cells, fraction, _)) in zip(left, frames):
        title = r"$t=0^{+}$" if t == 0 else f"t = {t:.4g} µs"
        label(start+panel/2, 7.78, title, 13, SEA, "center", "bold")
        ax = axes(start, 8.04, panel, panel)
        mapped(ax, xlim, xlim, "y")
        image = ax.imshow(h.T, extent=(x[0], x[-1], y[0], y[-1]), origin="lower",
                          interpolation="none", cmap=thickness, vmin=0, vmax=top)
        ax = axes(start, 12.47, panel, side)
        mapped(ax, xlim, zlim, "z")
        ax.set_xlabel("x (µm)")
        section = PolyCollection(cells, array=fraction, cmap=liquid, norm=Normalize(0., 1.),
                                 linewidths=0, antialiased=False)
        ax.add_collection(section)
    bar(image, 13.47, 8.04, .13, panel)
    bar(section, 13.47, 12.47, .13, side)
    line(height-.55)
    label(.47, height-.28, "时间从脉冲加载结束起算。投影厚度包含光轴上全部液相。", 10.5, MUTED)
    spacings = sorted(set(round(f[4], 6) for f in frames))
    label(width-.46, height-.28, "最细格长  " + " / ".join(f"{s:.4g}" for s in spacings)
          + " µm", 10.5, MUTED, "right")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "laser_vof.png", dpi=240, facecolor="white")
    fig.savefig(out / "laser_preview.png", dpi=100, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="YAML for this calculation")
    args = parser.parse_args()
    style()
    figure(args.case_dir, args.output_dir, args.binary.resolve(),
           args.input or args.case_dir.parent / "input.yaml")
