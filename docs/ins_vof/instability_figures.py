"""Render a tin drop's C = 0.5 surface and projected thickness on a CPU.

python docs/ins_vof/instability_figures.py CASE_DIR OUTPUT_DIR \
    --binary /path/to/extract_vof_slice [--steps 0 50 100]

Requires NumPy, Matplotlib, geometry.csv and 8-cubed Silo blocks. Triangle
streams go to the system temporary directory and are removed after plotting.
"""

import argparse
import csv
from itertools import groupby
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


INK, TEAL, MUTED = "#152f44", "#006d72", "#466277"
BACKGROUND, LINE = "#f5f8fa", "#cedbe0"
OCTANTS = np.indices((2, 2, 2)).reshape(3, -1).T
TETS = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7),
        (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))


def camera():
    """Orthonormal screen axes and the direction towards the viewer."""
    a, e = np.deg2rad([18., 32.])
    right = [np.cos(a), np.sin(a), 0.]
    eye = [np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)]
    return np.column_stack((right, np.cross(eye, right), eye))


def leaves(binary, plot):
    """Discard the other seven Silo variables as soon as each chunk arrives."""
    nodes, fractions = [], []
    count = 27 + 8*512
    with subprocess.Popen([binary, plot, "--cells"], stdout=subprocess.PIPE) as process:
        while True:
            raw = process.stdout.read(64 * count * 8)
            if not raw:
                break
            data = np.frombuffer(raw, dtype="=f8").reshape(-1, count)
            nodes.append(data[:, :27].copy())
            fractions.append(data[:, 27:27+512].copy())
        if process.wait():
            raise ValueError(f"Could not read {plot}")
    if not nodes:
        raise ValueError(f"Empty Silo file {plot}")
    faces = np.concatenate(nodes).reshape(-1, 3, 9) * 1.e6
    c = np.concatenate(fractions).reshape(-1, 8, 8, 8).transpose(0, 3, 2, 1)
    pitch = np.diff(faces, axis=2).min()
    if (not np.isfinite(c).all() or c.min() < 0 or c.max() > 1
            or not np.isfinite(faces).all() or pitch <= 0):
        raise ValueError(f"Invalid grid or volume fraction in {plot}")
    origin = faces[:, :, 0].min(axis=0)
    low = np.rint((faces[:, :, 0] - origin) / pitch).astype(np.int64)
    scale = np.rint((faces[:, 0, 1] - faces[:, 0, 0]) / pitch).astype(np.int64)
    expected = low[:, :, None] + scale[:, None, None] * np.arange(9)
    if (np.any(low % (8 * scale[:, None])) or np.any(scale & (scale - 1))
            or not np.allclose((faces - origin[None, :, None]) / pitch,
                               expected, atol=1.e-6, rtol=0)):
        raise ValueError(f"Expected aligned cubic AMR blocks in {plot}")
    return origin, pitch, low, scale, c


def dual_cells(binary, plot):
    """Build a dual cell around each distinct interior primal vertex.

    Query the leaf in each incident octant on the integer finest lattice.
    Repeated corners at hanging nodes identify the *same* coarse centre.
    No dense 3D array, prolongation of C, or extrapolation into gas is used.
    """
    origin, pitch, low, scale, c = leaves(binary, plot)
    extent = (low + 8*scale[:, None]).max(axis=0)
    strides = np.array([1, extent[0]+1, (extent[0]+1)*(extent[1]+1)])
    keys = low @ strides
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sizes = np.unique(scale)

    # Cell vertices strictly inside homogeneous blocks have no crossings.
    grid = np.indices((9, 9, 9)).reshape(3, -1).T
    boundary = grid[np.any((grid == 0) | (grid == 8), axis=1)]
    changes = (c.min(axis=(1, 2, 3)) < .5) & (c.max(axis=(1, 2, 3)) >= .5)
    distinct = np.unique(np.concatenate([
        key + s * (offsets @ strides)
        for key, s, mixed in zip(keys, scale, changes)
        for offsets in (grid if mixed else boundary,)
    ]))
    for start in range(0, len(distinct), 16384):
        vertex = (distinct[start:start+16384, None] // strides) % (extent+1)
        vertex = vertex[np.all((vertex > 0) & (vertex < extent), axis=1)]
        if not len(vertex):
            continue
        q = vertex[:, None, :] + OCTANTS - 1
        probes, inverse = np.unique((q // 8 * 8 @ strides).ravel(), return_inverse=True)
        block = np.full(len(probes), -1, dtype=int)
        corners = (probes[:, None] // strides) % (extent+1)
        for size in sizes:
            addresses = (corners // (8*size) * (8*size)) @ strides
            idx = order[np.minimum(np.searchsorted(sorted_keys, addresses), len(keys)-1)]
            here = (keys[idx] == addresses) & (scale[idx] == size)
            block[here] = idx[here]
        if (block < 0).any():
            raise ValueError(f"Missing AMR leaf around a vertex in {plot}")
        b = block[inverse].reshape(-1, 8)
        ijk = (q - low[b]) // scale[b, None]
        values = c[b, ijk[:, :, 0], ijk[:, :, 1], ijk[:, :, 2]]
        cut = (values.min(axis=1) < .5) & (values.max(axis=1) >= .5)
        if not cut.any():
            continue
        centres = low[b[cut]] + (ijk[cut] + .5) * scale[b[cut], None]
        yield (origin + pitch * centres) @ camera(), values[cut]


def facets(xyz, c):
    """March a consistent six-tetrahedron subdivision of each dual cell."""
    for tet in TETS:
        val = c[:, tet]
        code = (val >= .5) @ np.array([1, 2, 4, 8])
        # A sign pattern and its complement have the same edge intersections.
        code = np.minimum(code, 15-code)
        for pattern in range(1, 8):
            chosen = code == pattern
            if not chosen.any():
                continue
            bit = pattern & (1 << np.arange(4))
            a, b = np.flatnonzero(bit), np.flatnonzero(~bit.astype(bool))
            if len(a) > len(b):
                a, b = b, a
            vertices, values = xyz[chosen][:, tet], val[chosen]

            def crossing(i, j):
                t = (.5 - values[:, i]) / (values[:, j] - values[:, i])
                return vertices[:, i] + t[:, None] * (vertices[:, j] - vertices[:, i])

            if len(a) == 1:
                yield np.stack([crossing(a[0], j) for j in b], axis=1)
            else:
                p, q, r, s = (crossing(i, j) for i in a for j in b)
                yield np.stack((p, q, s), axis=1)
                yield np.stack((p, s, r), axis=1)


def surface(binary, plot, path):
    """Spool triangle batches and record the common physical view bounds."""
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    with path.open("wb") as stream:
        for xyz, c in dual_cells(binary, plot):
            for tri in facets(xyz, c):
                pts = tri[:, :, :2].reshape(-1, 2)
                lo = np.minimum(lo, pts.min(axis=0))
                hi = np.maximum(hi, pts.max(axis=0))
                stream.write(tri.astype(np.float32).tobytes())
    if not np.isfinite(lo).all():
        raise ValueError(f"No C = 0.5 surface in {plot}")
    return np.r_[lo, hi]


def rasterize(tri, depth, tint):
    """Orthographic z test with flat lighting from actual facet normals."""
    ny, nx = depth.shape
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    normal = np.cross(a, b)
    low = np.maximum(0, np.ceil(tri[:, :, :2].min(axis=1)).astype(int))
    high = np.minimum([nx-1, ny-1], np.floor(tri[:, :, :2].max(axis=1)).astype(int))
    size = high - low + 1
    valid = np.all(size > 0, axis=1) & (np.abs(normal[:, 2]) > 1.e-12)
    if not valid.any():
        return
    p, a, b = tri[valid, 0], a[valid], b[valid]
    low, size, normal = low[valid], size[valid], normal[valid]
    det = normal[:, 2].copy()
    normal *= (np.sign(det) / np.linalg.norm(normal, axis=1))[:, None]
    light = np.array([-.46, .55, .70])
    light /= np.linalg.norm(light)
    half = light + [0., 0., 1.]
    half /= np.linalg.norm(half)
    diffuse = np.maximum(0., normal @ light)
    specular = np.maximum(0., normal @ half)**24
    shade = .13 + .57*diffuse + .12*normal[:, 2] + .18*specular

    # Enumerate only pixels inside facet bounding boxes. Limit each working
    # set independently of the number and projected size of the triangles.
    counts = size[:, 0] * size[:, 1]
    prefix = np.r_[0, np.cumsum(counts)]
    start = 0
    while start < len(counts):
        stop = max(start+1, np.searchsorted(prefix, prefix[start]+250000, side="right")-1)
        ids = np.repeat(np.arange(start, stop), counts[start:stop])
        local = np.arange(len(ids)) + prefix[start] - prefix[ids]
        x = low[ids, 0] + local % size[ids, 0]
        y = low[ids, 1] + local // size[ids, 0]
        dx, dy = x - p[ids, 0], y - p[ids, 1]
        u = (dx*b[ids, 1] - dy*b[ids, 0]) / det[ids]
        v = (dy*a[ids, 0] - dx*a[ids, 1]) / det[ids]
        inside = (u >= -1.e-9) & (v >= -1.e-9) & (u + v <= 1+1.e-9)
        i, x, y = ids[inside], x[inside], y[inside]
        z = p[i, 2] + u[inside]*a[i, 2] + v[inside]*b[i, 2]
        np.maximum.at(depth, (y, x), z)
        front = z == depth[y, x]
        tint[y[front], x[front]] = shade[i[front]]
        start = stop


def render(path, window):
    x0, x1, y0, y1 = window
    pitch = (x1 - x0) / 1100
    depth = np.full((round((y1-y0) / pitch), 1100), -np.inf)
    tint = np.full(depth.shape, np.nan, dtype=np.float32)
    with path.open("rb") as stream:
        while True:
            tri = np.fromfile(stream, dtype=np.float32, count=32768*9)
            if not len(tri):
                break
            tri = tri.reshape(-1, 3, 3).astype(float)
            tri -= [x0, y0, 0.]
            tri /= pitch
            tri[:, :, :2] -= .5
            rasterize(tri, depth, tint)
    return tint


def columns(path, wanted):
    """Accumulate every recorded layer by its exact square footprint."""
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        which = [header.index(k) for k in ("x", "y", "dx", "thickness")]
        step_col = header.index("step")
        for step, group in groupby(rows, key=lambda row: int(row[step_col])):
            if step not in wanted:
                continue
            tab = np.array([[float(row[i]) for i in which] for row in group])
            if (not np.isfinite(tab).all() or (tab[:, 2] <= 0).any()
                    or (tab[:, 3] < 0).any()):
                raise ValueError(f"Invalid projection data at step {step}")
            x, y, dx, h = tab[tab[:, 3] > 0].T * 1.e6
            pitch = dx.min()
            x0, y0 = (x-.5*dx).min(), (y-.5*dx).min()
            coords = np.array([x-.5*dx-x0, y-.5*dx-y0, dx]) / pitch
            if not np.allclose(coords, np.rint(coords), rtol=0, atol=1.e-3):
                raise ValueError(f"Misaligned projected columns at step {step}")
            i, j, size = np.rint(coords).astype(int)
            nx, ny = (i+size).max(), (j+size).max()
            field = np.zeros((ny, nx))
            for s in np.unique(size):
                match = size == s
                ii, jj, hh = i[match], j[match], h[match]
                for di in range(s):
                    for dj in range(s):
                        np.add.at(field, (jj+dj, ii+di), hh)
            if abs(field.sum()*pitch**2 / np.sum(h*dx**2) - 1) > 5.e-5:
                raise ValueError(f"Inconsistent thickness integral at step {step}")
            yield step, [x0, y0, x0+pitch*nx, y0+pitch*ny], field


def snapshots(folder, selected):
    files = {int(p.stem[3:]): p for p in folder.glob("plt*.silo") if p.stem[3:].isdigit()}
    times = {}
    with (folder / "geometry.csv").open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        index, clock = header.index("step"), header.index("time")
        for step, group in groupby(rows, key=lambda row: int(row[index])):
            if step in files:
                times[step] = 1.e6 * float(next(group)[clock])
    if not times:
        raise ValueError("No common steps in geometry.csv and Silo outputs")
    if selected is None:
        selected = sorted(times)
        if len(selected) > 6:
            t = np.array([times[k] for k in selected])
            indices = [0]
            for n, target in enumerate(np.linspace(t[0], t[-1], 6)[1:-1], 1):
                i = indices[-1]+1
                indices.append(i + int(np.argmin(abs(t[i:len(t)-(5-n)] - target))))
            selected = [selected[i] for i in indices + [-1]]
    missing = set(selected) - times.keys()
    if missing:
        raise ValueError(f"Missing geometry or Silo files at steps {sorted(missing)}")
    return [(step, times[step], files[step]) for step in sorted(set(selected))]


def view(bounds):
    """One scale for all snapshots of a physical quantity, retaining all fragments."""
    pairs = np.asarray(bounds)
    lo, hi = pairs[:, :2].min(axis=0), pairs[:, 2:].max(axis=0)
    cx, cy = (lo + hi) / 2
    width = 1.10 * max(hi[0]-lo[0], (hi[1]-lo[1])/1.1)
    height = max(.45*width, 1.10*(hi[1]-lo[1]))
    return cx-.5*width, cx+.5*width, cy-.5*height, cy+.5*height


def draw(folder, frames, products, surface_plot):
    window = view([products[s][0] for s, _, _ in frames])
    x0, x1, y0, y1 = window
    n = len(frames)
    cols = 2 if n == 4 else min(3, n)
    rows = (n+cols-1) // cols
    w = 4.05 if cols == 3 else (4.6 if cols == 2 else 7.)
    h = w * (y1-y0) / (x1-x0)
    left, gap = (.26, .15) if surface_plot else (.82, .31)
    span = cols*w + (cols-1)*gap
    width = left + span + (.26 if surface_plot else 1.14)
    row_gap = .51 if surface_plot else .64
    top = 1.34
    bottom = top + rows*h + (rows-1)*row_gap
    height = bottom + (.68 if surface_plot else .77)
    fig = plt.figure(figsize=(width, height), facecolor="white")

    def axes(x, y, a, b):
        return fig.add_axes((x/width, 1-(y+b)/height, a/width, b/height))

    def label(x, y, title, size, color=INK, weight="normal", align="left"):
        fig.text(x/width, 1-y/height, title, ha=align, va="center",
                 fontsize=size, color=color, weight=weight)

    if surface_plot:
        title = "Liquid tin morphology"
        subtitle = "C = 0.5 isosurface    /    Orthographic view    /    Flat facet lighting"
        cmap = LinearSegmentedColormap.from_list(
            "tin", ["#112e47", "#28526d", "#56849b", "#96beca", "#e1eef0"])
        limit = 1.
    else:
        title = "Projected liquid thickness"
        subtitle = "View along the optical axis    /    All liquid layers included"
        cmap = LinearSegmentedColormap.from_list(
            "sheet", [(0., "#bee9e4"), (.08, "#55beba"), (.24, "#19888f"),
                      (.56, "#245685"), (1., "#292759")])
        limit = max(products[step][1].max() for step, _, _ in frames)
    label(.26, .29, title, 17, weight="bold")
    label(.27, .64, subtitle, 10.5, MUTED)
    fig.add_artist(Line2D([.26/width, 1-.26/width], [1-.86/height]*2,
                          lw=.9, color=LINE, transform=fig.transFigure))
    for index, (step, time, _) in enumerate(frames):
        row, col = divmod(index, cols)
        in_row = min(n - row*cols, cols)
        x = left + (col + .5*(cols-in_row))*(w+gap)
        y = top + row*(h+row_gap)
        label(x+.03, y-.23, f"t = {time:.5g} µs", 11.5, TEAL, "bold")
        label(x+w-.03, y-.23, f"Step {step}", 9, MUTED, align="right")
        ax = axes(x, y, w, h)
        bounds, data = products[step]
        if surface_plot:
            image = render(data, window)
            extent = window
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            image = np.ma.masked_equal(data, 0.)
            extent = np.asarray(bounds)[[0, 2, 1, 3]]
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if col == 0:
                ax.set_ylabel("y (µm)")
            else:
                ax.tick_params(left=False, labelleft=False)
            if row == rows-1:
                ax.set_xlabel("x (µm)")
            else:
                ax.tick_params(bottom=False, labelbottom=False)
        artist = ax.imshow(image, origin="lower", extent=extent,
                           cmap=cmap, vmin=0., vmax=limit, interpolation="none",
                           resample=False, aspect="equal")
        ax.set(xlim=(x0, x1), ylim=(y0, y1))
    if surface_plot:
        triad = axes(width-1.31, .02, 1.05, .8)
        triad.set(xlim=(-1.4, 1.4), ylim=(-.96, 1.18))
        triad.set_axis_off()
        for axis, (a, b, _) in zip("xyz", camera()):
            triad.annotate("", xy=(a, b), xytext=(0, 0),
                           arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2,
                                           shrinkA=0, shrinkB=0))
            triad.text(1.2*a, 1.2*b, axis, color=INK, fontsize=9, ha="center", va="center")
        unit = 10.**np.floor(np.log10((x1-x0)/4))
        distance = max(val*unit for val in (1, 2, 5) if val*unit <= (x1-x0)/4)
        length = w * distance / (x1-x0)
        fig.add_artist(Line2D([left/width, (left+length)/width], [1-(bottom+.34)/height]*2,
                              color=INK, lw=2.8, solid_capstyle="butt", transform=fig.transFigure))
        label(left+length+.11, bottom+.34, f"{distance:g} µm", 10.5)
        label(width-left, bottom+.34, "Same scale and viewing angle throughout",
              10, MUTED, align="right")
    else:
        cb = fig.colorbar(artist, cax=axes(left+span+.25, top, .145, bottom-top))
        cb.ax.set_title("µm", fontsize=10, color=MUTED, pad=9)
        cb.outline.set_visible(False)
    fig.savefig(folder / ("shape.png" if surface_plot else "thickness.png"), dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "axes.facecolor": BACKGROUND, "axes.edgecolor": LINE,
                         "axes.linewidth": .65, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelsize": 9, "ytick.labelsize": 9})
    frames = snapshots(args.case_dir, args.steps)
    selected = {step for step, _, _ in frames}
    fields = {step: (box, h) for step, box, h in
              columns(args.case_dir / "geometry.csv", selected)}
    draw(args.output_dir, frames, fields, False)
    del fields
    with tempfile.TemporaryDirectory(prefix="tin_surface_") as scratch:
        parts = {}
        for step, _, plot in frames:
            print(f"Extracting C = 0.5 at step {step}", flush=True)
            path = Path(scratch) / f"{step}.bin"
            parts[step] = surface(args.binary.resolve(), plot, path), path
        draw(args.output_dir, frames, parts, True)


if __name__ == "__main__":
    main()
