"""Plot azimuthal amplitudes and breakup counts from the rim analysis CSVs.

python rim_figures.py ANALYSIS_DIR OUTPUT_DIR [--control CONTROL_ANALYSIS_DIR] [--geometry CSV]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


INK, MUTED, LINE = "#142f44", "#476377", "#cfdee4"
TEAL, BLUE, OCHRE = "#007e7c", "#236399", "#b65c20"
MODES = {6: (TEAL, "o"), 10: ("#ac3960", "D"), 4: (OCHRE, "s"), 8: ("#6157aa", "^")}
WIDTH, HEIGHT = 12.9, 8.68
LEFT, TOP = (1.04, 7.30), (1.77, 5.13)
PANEL_W, PANEL_H = 5.12, 2.29


def table(path):
    """Keep textual source names and preserve missing numerical observations."""
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    result = {}
    for key in fields:
        if key == "source":
            result[key] = np.array([row[key].strip() for row in rows], dtype=str)
        else:
            result[key] = np.array([float(row[key].strip() or "nan") for row in rows])
    result["us"] = result["time"] * 1.e6
    return result


def load(folder):
    return {name: table(folder / f"{name}.csv")
            for name in ("rim_modes", "rim_history", "satellite_history", "satellites")}


def label(fig, x, top, text, size=10.5, color=INK, weight="normal", align="left"):
    fig.text(x/WIDTH, 1-top/HEIGHT, text, fontsize=size, color=color, weight=weight,
             ha=align, va="center")


def canvas(title, subtitle, footer, comparison):
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    label(fig, .38, .37, title, 18, weight="bold")
    label(fig, .39, .85, subtitle, 11, MUTED)
    if comparison:
        handles = [Line2D([], [], color=INK, lw=2, label="Perturbed"),
                   Line2D([], [], color=INK, lw=1.8, ls=(0, (4, 2)), label="Zero perturbation")]
        fig.legend(handles=handles, loc="center right", ncol=2,
                   bbox_to_anchor=(.972, 1-.38/HEIGHT), borderaxespad=0,
                   frameon=False, handlelength=2.7, columnspacing=1.8)
    for y in (1.16, 8.08):
        fig.add_artist(Line2D([.38/WIDTH, 1-.38/WIDTH], [1-y/HEIGHT]*2,
                              color=LINE, lw=.85, transform=fig.transFigure))
    label(fig, .39, 8.38, footer, 10, MUTED)
    return fig


def panel(fig, row, col, title):
    x, y = LEFT[col], TOP[row]
    letter = "ABCD"[2*row + col]
    label(fig, x, y-.30, letter, 12, TEAL, "bold")
    label(fig, x+.29, y-.30, title, 12, weight="bold")
    ax = fig.add_axes([x/WIDTH, 1-(y+PANEL_H)/HEIGHT, PANEL_W/WIDTH, PANEL_H/HEIGHT])
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.75, color="#dee8ec")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return ax


def time_window(runs):
    samples = np.concatenate([run[key]["us"] for run in runs
                              for key in ("rim_modes", "rim_history", "satellite_history")])
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        raise ValueError("No finite observation times in the analysis")
    lo, hi = samples.min(), samples.max()
    pad = .018 * (hi-lo) if hi > lo else max(.01, .04*abs(lo))
    return lo-pad, hi+pad


def trajectory(ax, t, y, color, marker, control, discrete=False):
    """Use open points for isolated samples and leave every NaN gap visible."""
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    valid = np.isfinite(t) & np.isfinite(y)
    if not valid.any():
        return None
    stride = max(1, len(t)//16)
    # Retain the first and last point in each valid interval even on long runs.
    marks = np.flatnonzero(valid & ((np.arange(len(t)) % stride == 0)
                                    | ~np.r_[False, valid[:-1]]
                                    | ~np.r_[valid[1:], False]))
    ax.plot(t, y, color=color, lw=1.55 if control else 1.85,
            ls=(0, (4, 2.4)) if control else "-", alpha=.85 if control else 1.,
            drawstyle="steps-post" if discrete else "default",
            marker=marker, markevery=marks.tolist(), ms=4.3 if control else 5.,
            mfc="white" if control else color, mec=color, mew=1.1)
    return float(np.max(y[valid]))


def ordinate(ax, high, integer=False):
    """Keep measured zeros above the baseline and label only physical values."""
    if high <= 0:
        high = 1.
    locator = MaxNLocator(nbins=5, integer=integer, min_n_ticks=2,
                          steps=[1, 2, 2.5, 4, 5, 10])
    ticks = locator.tick_values(0., high)
    ticks = ticks[(ticks >= 0) & (ticks <= high*1.10)]
    ax.set_yticks(ticks)
    ax.set_ylim(-.048*high, 1.11*high)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))


def time_axes(ax, window, ylabel):
    ax.set(xlim=window, xlabel="Time (µs)", ylabel=ylabel)
    ticks = MaxNLocator(nbins=6).tick_values(*window)
    ax.set_xticks(ticks[(ticks >= max(0, window[0])) & (ticks <= window[1])])


def unavailable(ax, message):
    ax.set_yticks([])
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center",
            color=MUTED, fontsize=11)


def modes(runs, window, out):
    primary = runs[0]["rim_history"]
    resolved = np.count_nonzero(np.isfinite(primary["mean_ridge"])) >= 3
    detail = ("The ridge follows the raised rim." if resolved else
              "Too few complete raised rims for a growth curve.")
    fig = canvas("Azimuthal amplitudes of the tin sheet",
                 "The front is the outer contour of the main sheet. " + detail,
                 "Amplitudes are lengths. Missing estimates leave gaps. "
                 "Modes 4 and 8 provide a reference for grid-aligned structure.",
                 len(runs) > 1)
    for row, source in enumerate(("front", "ridge")):
        if row and not resolved:
            for col, (key, title, color) in enumerate((
                    ("ridge_coverage", "Angular coverage of the raised rim", TEAL),
                    ("underresolved", "Sheet area thinner than two cells", OCHRE))):
                ax = panel(fig, row, col, title)
                time_axes(ax, window, "Fraction (%)")
                if not col:
                    ax.axhline(90, color=MUTED, ls=":", lw=1)
                    ax.text(.02, .84, "90% coverage threshold", transform=ax.transAxes,
                            color=MUTED, fontsize=9)
                for k, run in enumerate(runs):
                    data = run["rim_history"]
                    trajectory(ax, data["us"], 100*data[key], color, "o", k > 0)
                ordinate(ax, 100)
            continue
        for col, orders in enumerate(((6, 10), (4, 8))):
            title = ("Projected front", "Raised rim")[row]
            if col:
                title += "  /  reference"
            ax = panel(fig, row, col, title)
            time_axes(ax, window, r"Amplitude $A_m$ (µm)")
            maxima, handles = [], []
            for m in orders:
                color, marker = MODES[m]
                handles.append(Line2D([], [], color=color, marker=marker, ms=5, lw=1.8,
                                      label=f"m = {m}"))
                for k, run in enumerate(runs):
                    data = run["rim_modes"]
                    select = (data["source"] == source) & (data["m"] == m)
                    peak = trajectory(ax, data["us"][select], data["amplitude"][select]*1.e6,
                                      color, marker, k > 0)
                    if peak is not None:
                        maxima.append(peak)
            fig.legend(handles=handles, ncol=2, frameon=False, loc="center right",
                       bbox_to_anchor=((LEFT[col]+PANEL_W)/WIDTH, 1-(TOP[row]-.30)/HEIGHT),
                       borderaxespad=0, handlelength=1.55, columnspacing=1.1,
                       handletextpad=.53, fontsize=9.5)
            if maxima:
                ordinate(ax, max(maxima))
            else:
                unavailable(ax, f"No valid {source} amplitudes")
    fig.savefig(out / "modes.png", dpi=150)
    plt.close(fig)


def diameter_sample(run):
    """Select the last frame, falling back to the largest earlier accepted sample."""
    history = run["satellite_history"]
    particles = run["satellites"]
    valid = np.flatnonzero(np.isfinite(history["us"]) & np.isfinite(history["step"]))
    if not len(valid):
        return np.empty(0), "No recorded frames"
    valid = valid[np.argsort(history["step"][valid], kind="stable")]
    last = valid[-1]
    accepted = history["accepted"]
    measured = valid[np.isfinite(accepted[valid])]
    if not len(measured):
        return np.empty(0), "No valid satellite counts"
    if accepted[measured].max() == 0:
        status = "0 accepted at all times" if len(measured) == len(valid) else "0 in valid frames"
        return np.empty(0), status
    good = ((particles["accepted"] == 1) & np.isfinite(particles["diameter"])
            & (particles["diameter"] > 0))
    available = measured[(accepted[measured] > 0)
                         & np.isin(history["step"][measured], particles["step"][good])]
    if not len(available):
        return np.empty(0), "No valid diameter records"
    chosen = last if last in available else available[np.argmax(accepted[available])]
    take = good & (particles["step"] == history["step"][chosen])
    values = particles["diameter"][take] * 1.e6
    time = history["us"][chosen]
    if chosen == last:
        status = f"Final  {time:.5g} µs    n = {len(values)}"
    else:
        final = f"{int(accepted[last])}" if np.isfinite(accepted[last]) else "unavailable"
        status = f"Peak sample  {time:.5g} µs    n = {len(values)}    Final count {final}"
    return values, status


def diameters(fig, ax, runs):
    samples = [diameter_sample(run) for run in runs]
    names = ("Perturbed", "Control") if len(runs) == 2 else ("Case",)
    all_values = np.concatenate([values for values, _ in samples])
    if not len(all_values):
        ax.set_axis_off()
        message = ("No accepted satellites"
                   if all(text.startswith("0 ") for _, text in samples)
                   else "No diameter sample")
        ax.text(.5, .71, message, ha="center", va="center", transform=ax.transAxes,
                fontsize=14, color=INK, weight="bold")
        for k, (_, status) in enumerate(samples):
            excluded = runs[k]["satellite_history"]["discarded"]
            finite = excluded[np.isfinite(excluded)]
            peak = f"Peak excluded count {int(finite.max())}" if len(finite) else ""
            details = "    ·    ".join(item for item in (names[k], status, peak) if item)
            ax.text(.5, .46-.19*k, details, transform=ax.transAxes, ha="center",
                    va="center", fontsize=9.5, color=MUTED)
        return

    # Both runs use the same physical diameter bins. Only one frame per run
    # contributes, so a persistent drop is never counted in several frames.
    count = min(14, max(5, int(np.ceil(np.sqrt(len(all_values))))))
    edges = np.linspace(0, 1.05*all_values.max(), count+1)
    centres = .5 * (edges[1:] + edges[:-1])
    active = sum(bool(len(values)) for values, _ in samples)
    width = .84 * (edges[1]-edges[0]) / active
    position = ax.get_position()
    ax.set_position([position.x0, position.y0, position.width,
                     position.height - (.11 + .22*len(samples))/HEIGHT])
    high = 0
    for k, (values, status) in enumerate(samples):
        text = f"{names[k]}    ·    {status}" if len(samples) == 2 else status
        label(fig, LEFT[1], TOP[1]+.08+.22*k, text, 9, MUTED)
        if not len(values):
            continue
        freq = np.histogram(values, bins=edges)[0]
        high = max(high, int(freq.max()))
        offset = (k-.5)*width if active > 1 else 0
        use = freq > 0
        ax.bar(centres[use]+offset, freq[use], width=.98*width,
               color="white" if k else BLUE, edgecolor=BLUE,
               hatch="///" if k else None, linewidth=1., ls="--" if k else "-")
    ax.set(xlim=(0, edges[-1]), xlabel="Equivalent diameter (µm)", ylabel="Drops per bin")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ordinate(ax, high, integer=True)


def breakup(runs, window, out):
    fig = canvas("Ligaments and satellite candidates",
                 "Components use C ≥ 0.5. The largest is excluded. "
                 "Thin sheets may break into apparent fragments at this threshold.",
                 "Counts refer to individual snapshots. The diameter distribution uses "
                 "the final frame or the peak sample if the final frame is empty.",
                 len(runs) > 1)
    panels = (("rim_history", "ligaments", "Resolved radial ligaments", TEAL),
              ("satellite_history", "accepted", "Satellite candidates", BLUE),
              ("satellite_history", "discarded", "Components below the cell cutoff", OCHRE))
    for index, (source, key, title, color) in enumerate(panels):
        ax = panel(fig, index//2, index % 2, title)
        time_axes(ax, window, "Count")
        maxima = []
        for k, run in enumerate(runs):
            data = run[source]
            peak = trajectory(ax, data["us"], data[key], color, "o", k > 0, discrete=True)
            if peak is not None:
                maxima.append(peak)
        if maxima:
            ordinate(ax, max(maxima), integer=True)
        else:
            unavailable(ax, "No valid counts")
    diameters(fig, panel(fig, 1, 1, "Candidate diameter distribution"), runs)
    fig.savefig(out / "breakup.png", dpi=150)
    plt.close(fig)


def outline(folder, geometry, history, out):
    """Overlay the last complete rim on the conserved thickness projection."""
    from instability_figures import columns
    good = np.flatnonzero(np.isfinite(history["mean_ridge"]))
    if not len(good):
        raise ValueError("No valid raised rim to overlay")
    k = good[-1]
    step = int(history["step"][k])
    profiles = table(folder / "rim_profile.csv")
    select = profiles["step"] == step
    theta = profiles["theta"][select]
    cx, cy = (1.e6*history[key][k] for key in ("center_x", "center_y"))
    _, box, h = next(columns(geometry, {step}))
    fig = plt.figure(figsize=(12.5, 5.85))
    t = history["us"][k]
    fig.text(.045, .92, f"Tin sheet at {t:.4g} µs", fontsize=18, weight="bold")
    fig.text(.045, .86, "Axial liquid thickness and the two measured contours", color=MUTED)
    left = fig.add_axes([.078, .14, .318, .66])
    image = left.imshow(np.ma.masked_equal(h, 0.), origin="lower", interpolation="none",
                        extent=np.asarray(box)[[0, 2, 1, 3]], cmap="viridis", vmin=0)
    fig.colorbar(image, cax=fig.add_axes([.41, .14, .012, .66])).set_label("Thickness (µm)")
    left.set(xlabel="x (µm)", ylabel="y (µm)")
    right = fig.add_axes([.556, .14, .405, .66])
    for key, color, name in (("front", INK, "Outer contour"), ("ridge", "#dc432a", "Raised rim")):
        r = profiles[key][select]*1.e6
        right.plot(np.rad2deg(theta), r, color=color, lw=1.25, label=name)
        x, y = cx+r*np.cos(theta), cy+r*np.sin(theta)
        left.plot(np.r_[x, x[0]], np.r_[y, y[0]], color=color, lw=1.1)
    left.margins(.045)
    right.set(xlim=(0, 360), xticks=np.arange(0, 361, 60), xlabel="Azimuth (degrees)",
              ylabel="Radius (µm)")
    right.grid(axis="y", color=LINE, lw=.6)
    right.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False)
    fig.savefig(out / "outline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--geometry", type=Path, help="Overlay last valid raised rim on geometry.csv")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "axes.edgecolor": LINE, "axes.linewidth": .85,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.major.size": 3, "ytick.major.size": 3,
                         "xtick.labelsize": 9, "ytick.labelsize": 9})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = [load(args.analysis_dir)]
    if args.control is not None:
        cases.append(load(args.control))
    domain = time_window(cases)
    modes(cases, domain, args.output_dir)
    breakup(cases, domain, args.output_dir)
    if args.geometry is not None:
        outline(args.analysis_dir, args.geometry, cases[0]["rim_history"], args.output_dir)
