"""Extract a tin sheet's outer front, raised rim and breakup statistics.

Use the z projection from ins_vof. Each CSV row represents one time sample
or one object at a single time, with all dimensional quantities in SI.
"""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np


def components(mask, diagonal=False):
    """Label runs sharing an edge, optionally including corner contacts."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    parent = [0]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = []
    for j, row in enumerate(mask):
        cuts = np.flatnonzero(np.diff(np.concatenate(([False], row, [False]))))
        current = []
        start = 0
        for lo, hi in cuts.reshape(-1, 2):
            node = len(parent)
            parent.append(node)
            while start < len(previous) and previous[start][1] + diagonal <= lo:
                start += 1
            for k in range(start, len(previous)):
                left, _, pid = previous[k]
                if left >= hi + diagonal:
                    break
                a, b = root(node), root(pid)
                parent[max(a, b)] = min(a, b)
            labels[j, lo:hi] = node
            current.append((lo, hi, node))
        previous = current
    return np.array([root(i) for i in range(len(parent))], dtype=np.int32)[labels]


def project(rows, base_dx):
    """Conservatively rasterize projected layers onto their shared lattice."""
    x, y, dx, height, kind, level = rows.T
    pitch = dx.min()
    x0, y0 = (x - .5*dx).min(), (y - .5*dx).min()
    coords = np.array([(x - .5*dx - x0)/pitch, (y - .5*dx - y0)/pitch, dx/pitch])
    if not np.allclose(coords, np.rint(coords), atol=1.e-5, rtol=0):
        raise ValueError("Incompatible projected AMR lattices")
    i, j, n = np.rint(coords).astype(int)
    nx, ny = (i+n).max(), (j+n).max()
    h = np.zeros((ny, nx))
    tag = np.zeros(h.shape, dtype=np.int8)
    width = np.zeros_like(h)
    layers = np.zeros_like(tag, dtype=np.int32)
    # Projection pitch can be finer than every axial layer's coarsest cell.
    if np.any(dx > base_dx*np.exp2(-level)*(1 + 1.e-8)):
        raise ValueError("Projected pitch exceeds the specified AMR spacing")
    for size in np.unique(n):
        sel = n == size
        a, b = i[sel], j[sel]
        for u in range(size):
            for v in range(size):
                pos = b + v, a + u
                np.add.at(h, pos, height[sel])
                np.maximum.at(tag, pos, kind[sel].astype(np.int8))
                np.maximum.at(width, pos, base_dx * np.exp2(-level[sel]))
                np.add.at(layers, pos, 1)
    if not np.isclose(h.sum()*pitch**2, height @ (dx**2), rtol=1.e-9, atol=0):
        raise ValueError("Volume changed during projection")
    # Sum thickness for mass checks but exclude overlapping layers from
    # crest and strand detection, which require an unambiguous section.
    tag[layers > 1] = -1
    return x0 + (np.arange(nx)+.5)*pitch, y0 + (np.arange(ny)+.5)*pitch, h, tag, width, pitch


def outer_boundary(x, y, main, pitch, cx, cy, angles):
    """Exact radial exits from the union of occupied projected squares.

    Coarse cells subdivided in projection keep their original outer edges
    even if another part of the sheet is refined to a higher level.
    """
    filled = np.pad(main, 1)
    # A diagonal ray can leave through a corner between two face neighbours.
    ny, nx = main.shape
    interior = np.logical_and.reduce([filled[v:v+ny, u:u+nx]
                                      for v in range(3) for u in range(3)])
    j, i = np.nonzero(main & ~interior)
    u, v = x[i] - cx, y[j] - cy
    radii = np.full(len(angles), np.nan)
    for k, angle in enumerate(angles):
        lo, hi = np.zeros(len(i)), np.full(len(i), np.inf)
        for offset, direction in ((u, np.cos(angle)), (v, np.sin(angle))):
            if abs(direction) < 1.e-14:
                hi[np.abs(offset) > pitch*(.5 + 1.e-10)] = -1.
            else:
                mid, half = offset/direction, .5*pitch/abs(direction)
                lo = np.maximum(lo, mid - half)
                hi = np.minimum(hi, mid + half)
        exits = hi[hi - lo > 1.e-10*pitch]
        if len(exits):
            radii[k] = exits.max()
    return radii


def radial_profiles(x, y, h, tag, width, pitch, angles):
    """Trace the main projected sheet separately from detached fragments."""
    labels = components(h > .05 * width)
    weights = np.bincount(labels.ravel(), weights=h.ravel())
    if len(weights) < 2:
        raise ValueError("No resolved projected sheet")
    main = labels == np.argmax(weights[1:]) + 1
    water = h * main
    cx = water.sum(axis=0) @ x / water.sum()
    cy = water.sum(axis=1) @ y / water.sum()
    radius = np.hypot(x[None, :] - cx, y[:, None] - cy)
    dr = .5*pitch
    r = np.arange(0., radius[main].max() + 3*pitch, dr)
    i = (cx - x[0] + np.cos(angles[:, None])*r) / pitch
    j = (cy - y[0] + np.sin(angles[:, None])*r) / pitch
    ix, iy = np.floor(i).astype(int), np.floor(j).astype(int)
    a, b = i - ix, j - iy
    inside = (i > -1) & (j > -1) & (i < len(x)) & (j < len(y))
    ix = np.clip(ix + 1, 0, len(x))
    iy = np.clip(iy + 1, 0, len(y))
    pad = np.pad(water, 1)
    z = inside * ((1-b)*((1-a)*pad[iy, ix] + a*pad[iy, ix+1]) +
                  b*((1-a)*pad[iy+1, ix] + a*pad[iy+1, ix+1]))
    cell = np.clip(np.rint(j).astype(int), 0, len(y)-1), np.clip(np.rint(i).astype(int), 0, len(x)-1)
    wet = main[cell] & (i >= -.5) & (i < len(x)-.5) & (j >= -.5) & (j < len(y)-.5)
    front = outer_boundary(x, y, main, pitch, cx, cy, angles)
    ridge = np.full_like(front, np.nan)
    if not np.isfinite(front).any():
        raise ValueError("Missing main-sheet radial footprint")
    typical = np.nanmedian(front)
    # Look for a raised cross-section attached to a thinner sheet. Exclude
    # strand tips, deep internal maxima and inward samples in a hole.
    peaks = (z[:, 1:-1] >= z[:, :-2]) & (z[:, 1:-1] > z[:, 2:])
    for k, p in zip(*np.nonzero(peaks)):
        p += 1
        height = z[k, p]
        loc = cell[0][k, p], cell[1][k, p]
        scale = max(width[loc], height)
        if (r[p] < .60*typical or not wet[k, p] or not 0 <= tag[loc] < 3
                or front[k] - r[p] > 1.6*scale or height < width[loc]):
            continue
        q = max(0, p - int(np.ceil(scale/dr)))
        if (z[k, q] > .05*width[loc] and z[k, q] <= .85*height
                and wet[k, q:p+1].all()):
            ridge[k] = r[p]
    return cx, cy, main, radius, front, ridge


def harmonics(theta, r, order):
    """DFT on a full ring, with interpolation only across short angular gaps."""
    good = np.isfinite(r)
    idx = np.flatnonzero(good)
    coverage = good.mean()
    result = np.full((order, 2), np.nan)
    if (coverage < .90 or
            np.diff(np.r_[idx, idx[0] + len(r)]).max() - 1 > len(r)/(4*order)):
        return np.nan, result, coverage
    full = np.interp(theta, theta[good], r[good], period=2*np.pi)
    coeff = 2*np.fft.rfft(full - full.mean())[1:order+1] / len(r)
    result[:, 0], result[:, 1] = coeff.real, -coeff.imag
    return full.mean(), result, coverage


def strands(x, y, main, radius, front, h, tag, width, pitch, cx, cy):
    """Count extended, radially oriented connected cores on the main sheet."""
    mask = main & (tag >= 3) & (radius >= .60*np.nanmedian(front))
    labels = components(mask, diagonal=True)
    for label in np.unique(labels[mask]):
        jj, ii = np.nonzero(labels == label)
        dx = width[jj, ii].max()
        px, py = x[ii] - cx, y[jj] - cy
        angle = np.arctan2(py.mean(), px.mean())
        axial = px*np.cos(angle) + py*np.sin(angle)
        across = py*np.cos(angle) - px*np.sin(angle)
        length = np.ptp(axial) + pitch
        span = np.ptp(across) + pitch
        if length >= max(3*dx, 1.5*span, np.median(h[jj, ii])):
            yield angle, axial.min(), axial.max(), span, np.min(h[jj, ii])


def satellites(folder, out, min_cells):
    """Keep one sample per component per frame. The largest is the parent."""
    with (folder/'fragments.csv').open() as src, (out/'satellites.csv').open('w') as dst, \
            (out/'satellite_history.csv').open('w') as counts:
        table, history = (csv.writer(f, lineterminator='\n') for f in (dst, counts))
        table.writerow('step,time,fragment,cells,diameter,volume,accepted'.split(','))
        history.writerow('step,time,candidates,accepted,discarded'.split(','))
        for step, group in groupby(csv.DictReader(src), lambda f: int(f['step'])):
            parts = list(group)
            kept = 0
            for f in parts:
                if int(f['fragment']) == 1:
                    continue
                n = int(f['cells'])
                kept += n >= min_cells
                table.writerow([step, f['time'], f['fragment'], n,
                                2*float(f['equivalent_radius']), f['volume'], int(n >= min_cells)])
            history.writerow([step, parts[0]['time'], len(parts)-1, kept, len(parts)-1-kept])


def analyze(folder, out, base_dx, ntheta=384, order=16, min_cells=8):
    if not 0 < order < ntheta/2 or min_cells < 1 or not np.isfinite(base_dx) or base_dx <= 0:
        raise ValueError("Invalid angular or component resolution")
    out.mkdir(exist_ok=True, parents=True)
    theta = np.arange(ntheta)*(2*np.pi/ntheta)
    previous = {}
    with (folder/'history.csv').open() as f:
        log = {int(row['step']): row for row in csv.DictReader(f)}
    with (folder/'geometry.csv').open() as src, (out/'rim_history.csv').open('w') as dst, \
            (out/'rim_modes.csv').open('w') as spec, (out/'rim_profile.csv').open('w') as polar, \
            (out/'ligaments.csv').open('w') as cores:
        stats, modes, profiles, threads = (csv.writer(f, lineterminator='\n')
                                           for f in (dst, spec, polar, cores))
        stats.writerow('step,time,center_x,center_y,mean_front,mean_ridge,ridge_coverage,ligaments,neck_area_m2,level,underresolved,overlap'.split(','))
        modes.writerow('step,time,source,m,a,b,amplitude,relative,growth_rate,coverage,cells_per_wave'.split(','))
        profiles.writerow('step,time,theta,front,ridge'.split(','))
        threads.writerow('step,time,azimuth,inner_radius,outer_radius,core_width,min_thickness'.split(','))
        reader = csv.reader(src)
        keys = next(reader)
        cols = [keys.index(key) for key in ('x','y','dx','thickness','kind','level')]
        for step, group in groupby(reader, lambda row: int(row[0])):
            data = np.asarray(list(group), dtype=float)
            time = data[0, 1]
            x, y, h, tag, width, pitch = project(data[:, cols], base_dx)
            volume = h.sum()*pitch**2
            if not np.isclose(volume, float(log[step]['liquid_volume']), atol=0, rtol=1.e-7):
                raise ValueError(f"Liquid volume mismatch at step {step}")
            cx, cy, main, radius, front, ridge = radial_profiles(x, y, h, tag, width, pitch, theta)
            for angle, f, r in zip(theta, front, ridge):
                profiles.writerow([step, time, angle, f, r])
            means = []
            rim_dx = width[main & (radius >= .6*np.nanmedian(front))].max()
            for source, signal in (('front', front), ('ridge', ridge)):
                avg, coeff, coverage = harmonics(theta, signal, order)
                means.append(avg)
                for m, (a, b) in enumerate(coeff, 1):
                    amp = np.hypot(a, b)
                    cells = 2*np.pi*avg / (m*rim_dx)
                    key = source, m
                    rate = np.nan
                    if key in previous:
                        t0, a0 = previous[key]
                        if time > t0 and cells >= 6 and amp > .05*rim_dx and np.isfinite(a0):
                            rate = np.log(amp/a0) / (time - t0)
                    previous[key] = time, amp if cells >= 6 and amp > .05*rim_dx else np.nan
                    modes.writerow([step, time, source, m, a, b, amp, amp/avg, rate, coverage, cells])
            found = list(strands(x, y, main, radius, front, h, tag, width, pitch, cx, cy))
            for core in found:
                threads.writerow([step, time, *core])
            stats.writerow([step, time, cx, cy, *means, coverage, len(found),
                            np.count_nonzero(main & (tag == 4))*pitch**2,
                            int(data[:, cols[-1]].max()), np.mean(h[main] < 2*width[main]),
                            np.mean(tag[main] == -1)])
    satellites(folder, out, min_cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--base-dx', type=float, required=True, help='Root cell size in metres')
    parser.add_argument('--angles', type=int, default=384)
    parser.add_argument('--modes', type=int, default=16)
    parser.add_argument('--min-cells', type=int, default=8)
    args = parser.parse_args()
    analyze(args.case_dir, args.output, args.base_dx, args.angles, args.modes, args.min_cells)
