"""Track projected openings and liquid bridges in nonperiodic tin sheets.

python sheet_topology.py RUN REPORT --base-dx 1.6e-5 --interval 8 --plot

Pass --resume RUN2 for each continuation. Use the z projection of a cubic
mesh. A persistent feature is evidence in projection only. CSV units are SI.
"""
import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from pinch_history import unique_links
from rim_instability import components, project


def frames(runs):
    """Read one sample at a time. A restart supersedes the abandoned branch."""
    logs = []
    for folder in runs:
        with (folder / 'history.csv').open() as stream:
            log = {int(r['step']): (float(r['time']), float(r['liquid_volume']))
                   for r in csv.DictReader(stream)}
        if not log:
            raise ValueError(f'Empty history in {folder}')
        if logs:
            start = min(log)
            if start <= min(logs[-1]) or start not in logs[-1] or not np.allclose(
                    log[start], logs[-1][start], rtol=1.e-10, atol=0):
                raise ValueError(f'Inconsistent restart at step {start}')
        logs.append(log)

    previous, last_time = -1, -1.
    for index, (folder, log) in enumerate(zip(runs, logs)):
        stop = min(logs[index+1]) if index+1 < len(logs) else np.inf
        with (folder / 'geometry.csv').open() as stream:
            header = next(csv.reader(stream))
            fields = ['time', 'x', 'y', 'dx', 'thickness', 'kind', 'level', 'z']
            if 'half_span' in header:
                fields.append('half_span')
            cols = [header.index(name) for name in fields]
            for step, lines in groupby(stream, key=lambda line: int(line.partition(',')[0])):
                if step >= stop:
                    break
                data = np.loadtxt(lines, delimiter=',', usecols=cols, ndmin=2)
                t, volume = log[step]
                measured = np.sum(data[:, 3]**2 * data[:, 4])
                if (step <= previous or t <= last_time or not np.all(np.isfinite(data))
                        or np.any(data[:, 0] != t) or np.any(data[:, 3:5] <= 0)
                        or np.any(data[:, 5:7] != np.floor(data[:, 5:7]))
                        or np.any(data[:, 5:7] < 0) or np.any(data[:, 5] > 4)
                        or not np.isclose(measured, volume, rtol=1.e-7, atol=0)):
                    raise ValueError(f'Invalid geometry, clock or liquid volume at step {step}')
                previous, last_time = step, t
                yield step, t, data[:, 1:]


@dataclass
class Sheet:
    x: np.ndarray
    y: np.ndarray
    pitch: float
    h: np.ndarray
    dx: np.ndarray
    tag: np.ndarray
    gas: np.ndarray
    unsafe: np.ndarray
    underresolved: float


def projection(rows, base_dx):
    """Use face-connected liquid and corner-connected gas on a padded plane."""
    x, y, h, tag, dx, pitch = project(rows[:, :6], base_dx)
    labels = components(h > .05*dx)
    weight = np.bincount(labels.ravel(), weights=h.ravel())
    if len(weight) < 2:
        raise ValueError('No projected main sheet')
    main = labels == 1 + np.argmax(weight[1:])
    # The first gas label is the padded exterior. Any island captured by a
    # hole is flagged below and excluded from the reported dry area.
    gas = components(np.pad(~main, 1, constant_values=True), diagonal=True)[1:-1, 1:-1]
    clear = main & (tag >= 0)
    under = np.count_nonzero(clear & (h < 2*dx)) / max(1, clear.sum())

    # Two neighbouring intervals must share a nonzero axial span. Older
    # tables have only H, a lower bound for the occupied length.
    span = rows[:, 7] if rows.shape[1] > 7 else .5*rows[:, 3]
    if np.any(2*span < rows[:, 3]*(1 - 1.e-10)):
        raise ValueError('Axial interval shorter than the integrated thickness')
    z, half = np.zeros_like(h), np.zeros_like(h)
    i = np.rint((rows[:, 0] - x[0] - .5*(rows[:, 2]-pitch))/pitch).astype(int)
    j = np.rint((rows[:, 1] - y[0] - .5*(rows[:, 2]-pitch))/pitch).astype(int)
    stride = np.rint(rows[:, 2]/pitch).astype(int)
    for size in np.unique(stride):
        selected = stride == size
        a, b = i[selected], j[selected]
        center, extent = rows[selected, 6], span[selected]
        for u in range(size):
            for v in range(size):
                z[b+v, a+u], half[b+v, a+u] = center, extent
    unsafe = tag < 0
    for axis in (0, 1):
        a, b = [slice(None)]*2, [slice(None)]*2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        lost = (clear[a] & clear[b] &
                (np.abs(z[a]-z[b]) >= half[a]+half[b]-1.e-8*pitch))
        unsafe[a] |= lost
        unsafe[b] |= lost
    return Sheet(x, y, pitch, h, dx, tag, gas, unsafe, under)


def openings(sheet):
    """Integrate hole area and edge quality on the common projected lattice."""
    gas, h, dx, p = sheet.gas, sheet.h, sheet.dx, sheet.pitch
    if gas.max() <= 1:
        return {}
    inside = gas > 1
    dry = inside & (h <= .05*dx)
    j, i = np.nonzero(dry)
    n = int(gas.max()) + 1

    def counts(mask):
        return np.bincount(gas[mask], minlength=n)

    area = counts(dry)
    empty = counts(inside & (h == 0))
    # A thin liquid line crossing the hole can vanish at the wet threshold.
    # Check that the dry core survives as a single connected component.
    exact = components(inside & (h == 0), diagonal=True)
    parent = np.zeros(exact.max()+1, dtype=int)
    parent[exact[inside]] = gas[inside]
    cores = np.bincount(parent[1:], minlength=n)
    blocked = counts(inside & (~dry | sheet.unsafe))
    sx = np.bincount(gas[dry], weights=sheet.x[i], minlength=n)
    sy = np.bincount(gas[dry], weights=sheet.y[j], minlength=n)
    perimeter, thin, edge_dx = np.zeros((3, n))
    for axis in (0, 1):
        for direction in (-1, 1):
            neighbour = np.roll(gas, direction, axis=axis)
            edge = (gas == 0) & (neighbour > 1)
            label = neighbour[edge]
            perimeter += np.bincount(label, minlength=n)
            thin += np.bincount(label, weights=h[edge] < 2*dx[edge], minlength=n)
            np.maximum.at(edge_dx, label, dx[edge])
            blocked += np.bincount(label[sheet.unsafe[edge]], minlength=n)
    holes = {}
    for label in np.flatnonzero(area):
        cells = area[label]
        radius = np.sqrt(cells/np.pi)*p
        width = edge_dx[label]
        poor = thin[label] / perimeter[label]
        resolved = (not blocked[label] and cores[label] == 1 and empty[label] >= .8*cells
                    and poor <= .2 and 2*radius >= 4*width
                    and 4*cells*p >= 3*width*perimeter[label])
        holes[label] = dict(x=sx[label]/cells, y=sy[label]/cells, area=cells*p*p,
                            radius=radius, perimeter=perimeter[label]*p, dx=width,
                            edge_lt2=poor, dry_fraction=empty[label]/cells,
                            ambiguous=int(blocked[label] > 0), resolved=int(resolved))
    return holes


def bridges(sheet, holes):
    """Find short liquid sections bounded by gas and flaring at both ends.

    Different gas labels mean removing the section would join the holes or
    open a hole to the exterior. Equal labels give a liquid isthmus. Keep
    one narrowest chord per distinct cavity pair or local constriction.
    """
    found = []
    for axis in (0, 1):
        gas = np.pad(sheet.gas.T if axis else sheet.gas, 1, constant_values=1)
        rows, cuts = np.nonzero(np.diff((gas == 0).astype(np.int8), axis=1))
        for j, (left, right) in zip(rows[::2], cuts.reshape(-1, 2)):
            a, b = sorted((gas[j, left], gas[j, right+1]))
            n = right - left
            if (n*2 >= gas.shape[0] or any(label > 1 and
                    (label not in holes or n*sheet.pitch > 2*holes[label]['radius'])
                    for label in (a, b))):
                continue
            mid = (left+right+1)//2
            margin = max(1, int(np.ceil(.125*n)))
            lo, hi = left + 1 - margin, right + 1 + margin
            if lo <= 0 or hi >= gas.shape[1]:
                continue
            # Support over at least one width in each direction. At both
            # shoulders require liquid beyond both ends of the section.
            ends = []
            for sign in (-1, 1):
                for k in sorted({max(2, int(np.ceil(f*n))) for f in (1., 1.5, 2., 3., 4.)}):
                    q = j + sign*k
                    if not 0 < q < gas.shape[0]-1 or gas[min(j,q):max(j,q)+1, mid].any():
                        break
                    if not gas[q, lo:hi].any():
                        ends.append(q)
                        break
            if len(ends) != 2:
                continue
            cross = (j-1, slice(left, right))
            along = (slice(ends[0]-1, ends[1]), mid-1)
            shoulders = [(q-1, slice(lo-1, hi-1)) for q in ends]
            if axis:
                cross, along = cross[::-1], along[::-1]
                shoulders = [s[::-1] for s in shoulders]
            width = n*sheet.pitch
            dx = sheet.dx[cross].max()
            h = sheet.h[cross]
            y, x = (j-1, .5*(left+right-1))
            if axis:
                x, y = y, x
            tags = [set(sheet.tag[s]) for s in shoulders]
            rim = any(1 in tags[m] and 2 in tags[1-m] for m in (0, 1))
            valid = (width >= 4*dx and not sheet.unsafe[cross].any()
                     and not sheet.unsafe[along].any()
                     and np.all(sheet.h[along] >= 2*sheet.dx[along])
                     and all(label == 1 or holes[label]['resolved'] for label in (a, b)))
            found.append(dict(a=a, b=b, x=sheet.x[0]+x*sheet.pitch,
                              y=sheet.y[0]+y*sheet.pitch, axis=axis, width=width,
                              dx=dx, peak_h=h.max(), section_area=h.sum()*sheet.pitch,
                              offset=abs(2*j-ends[0]-ends[1]), film_rim=int(rim), resolved=int(valid)))
    result = []
    # Prefer the middle of a flat minimum over its first raster row.
    for item in sorted(found, key=lambda c: (c['width'], c['offset'])):
        a, b = item['a'], item['b']
        if not any(a == c['a'] and b == c['b'] and (a != b or
                   np.hypot(c['x']-item['x'], c['y']-item['y']) <= 2*item['width'])
                   for c in result):
            del item['offset']
            result.append(item)
    return result


def overlaps(previous, current):
    """Area intersections on the finer lattice, allowing the crop to move.

    Label -1 denotes resolved single-layer liquid, 0 uncertain liquid, 1
    exterior, and higher labels identify cavities local to each frame.
    """
    if not (np.any(previous.gas > 1) or np.any(current.gas > 1)):
        return {}
    reverse = previous.pitch > current.pitch
    fine, coarse = (current, previous) if reverse else (previous, current)
    scale = coarse.pitch/fine.pitch
    shift = (np.array([fine.x[0]-coarse.x[0], fine.y[0]-coarse.y[0]])/fine.pitch
             + .5*(scale-1))
    if (abs(scale-round(scale)) > 1.e-6 or
            np.max(abs(shift-np.rint(shift))) > 1.e-5):
        raise ValueError('Projection grids do not share a common lattice')

    def labels(sheet):
        result = sheet.gas.copy()
        result[(result == 0) & ~sheet.unsafe & (sheet.h >= 2*sheet.dx)] = -1
        return result

    i, j = [(np.arange(length)+int(round(offset)))//int(round(scale))
            for length, offset in zip((len(fine.x), len(fine.y)), shift)]
    first = labels(fine)
    second = labels(coarse)[np.ix_(j.clip(0, len(coarse.y)-1), i.clip(0, len(coarse.x)-1))]
    second[(j < 0) | (j >= len(coarse.y)), :] = 1
    second[:, (i < 0) | (i >= len(coarse.x))] = 1
    selected = (first > 1) | (second > 1)
    pairs = np.column_stack((first[selected], second[selected]))
    values, count = np.unique(pairs, axis=0, return_counts=True)
    return {tuple(row[::-1] if reverse else row): n*fine.pitch**2 for row, n in zip(values, count)}


def analyze(runs, out, base_dx, interval, max_underresolved=.1):
    """Follow unique intersections. Do not inherit identity across topology changes."""
    if not np.isfinite(base_dx) or base_dx <= 0 or interval <= 0 or not 0 <= max_underresolved <= 1:
        raise ValueError('Invalid base pitch, frame interval or resolution bound')
    out.mkdir(parents=True, exist_ok=True)
    old, before, old_bridges = {}, None, []
    hole_id = bridge_id = 0
    previous_step = previous_time = None

    with (out/'topology_history.csv').open('w', newline='') as history, \
            (out/'holes.csv').open('w', newline='') as hfile, \
            (out/'bridges.csv').open('w', newline='') as bfile, \
            (out/'topology_events.csv').open('w', newline='') as events:
        def table(stream, fields):
            writer = csv.DictWriter(stream, fieldnames=('step,time,' + fields).split(','),
                                    lineterminator='\n')
            writer.writeheader()
            return writer

        counts = table(history, 'underresolved,overlap,usable,holes,resolved_holes,persistent_holes,'
                       'hole_area,bridges,resolved_bridges,persistent_bridges,min_width')
        void = table(hfile, 'hole,x,y,area,radius,perimeter,dx,edge_lt2,dry_fraction,ambiguous,'
                     'resolved,streak,persistent,dr_dt')
        chord = table(bfile, 'bridge,a,b,x,y,axis,width,dx,peak_h,section_area,film_rim,'
                      'resolved,streak,persistent,dw_dt')
        event = table(events, 'previous_step,event,old_holes,new_holes,bridge')

        for step, t, rows in frames(runs):
            sheet = projection(rows, base_dx)
            holes = openings(sheet)
            sections = bridges(sheet, holes)
            usable = sheet.underresolved <= max_underresolved
            linked = before is not None and step - previous_step <= interval
            overlap = overlaps(before, sheet) if linked else {}
            parents, children = {b: [] for b in holes}, {a: [] for a in old}
            for (a, b), area in overlap.items():
                if a in old and b in holes and area >= .25*min(old[a]['area'], holes[b]['area']):
                    parents[b].append(a)
                    children[a].append(b)

            def record(name, source=(), dest=(), bridge=''):
                event.writerow(dict(step=step, time=t, previous_step=previous_step, event=name,
                                    old_holes='|'.join(str(old[a]['hole']) for a in source),
                                    new_holes='|'.join(str(holes[b]['hole']) for b in dest),
                                    bridge=bridge))

            def continue_track(item, prior, size, rate):
                valid = usable and item['resolved']
                passed = int(valid)*(1 + (prior['streak'] if prior else 0))
                item.update(streak=passed, persistent=int(passed >= 3))
                item[rate] = (item[size]-prior[size])/(t-previous_time) if prior else np.nan

            for b, item in holes.items():
                sources = parents[b]
                prior = None
                if len(sources) == 1 and len(children[sources[0]]) == 1:
                    prior = old[sources[0]]
                    item['hole'] = prior['hole']
                else:
                    hole_id += 1
                    item['hole'] = hole_id
                    if not linked:
                        record('initial' if before is None else 'after_gap', dest=[b])
                    elif not sources:
                        resolved = (before.underresolved <= max_underresolved and
                                    overlap.get((-1, b), 0.) >= .99*item['area'])
                        record('appeared_over_sheet' if resolved else 'appeared_uncertain', dest=[b])
                    elif len(sources) > 1:
                        simple = all(len(children[a]) == 1 for a in sources)
                        record('merge' if simple else 'ambiguous', sources, [b])
                continue_track(item, prior, 'radius', 'dr_dt')
                if item['streak'] == 3:
                    record('persistent_hole', dest=[b])
                void.writerow(dict(step=step, time=t, **item))
            if linked:
                exterior = set()
                for a, dest in children.items():
                    if len(dest) > 1:
                        record('split' if all(len(parents[b]) == 1 for b in dest)
                               else 'ambiguous', [a], dest)
                    elif not dest:
                        opened = overlap.get((a, 1), 0.) >= .25*old[a]['area']
                        record('exterior_overlap' if opened else 'lost', [a])
                        if opened:
                            exterior.add(a)
                # Associate a change of surrounding gas connectivity with
                # the previous chord. A missing chord by itself is ambiguous.
                by_id = {item['hole']: a for a, item in old.items()}
                for prior in old_bridges:
                    if prior['a'] == prior['b']:
                        continue
                    b = by_id[prior['b']]
                    if not prior['a']:
                        if b in exterior:
                            record('bridge_to_exterior', [b], bridge=prior['bridge'])
                    else:
                        a = by_id[prior['a']]
                        if len(children[a]) == 1 and children[a] == children[b]:
                            record('bridge_to_merge', [a, b], children[a], prior['bridge'])

            for c in sections:
                c['a'], c['b'] = sorted(holes[k]['hole'] if k > 1 else 0
                                        for k in (c['a'], c['b']))

            def nearby(a, b):
                return (a['a'] == b['a'] and a['b'] == b['b'] and a['axis'] == b['axis'] and
                        np.hypot(a['x']-b['x'], a['y']-b['y']) <= max(a['width'], b['width']))

            match = unique_links(sections, old_bridges, nearby) if linked else {}
            for i, c in enumerate(sections):
                prior = old_bridges[match[i]] if i in match else None
                if not prior:
                    bridge_id += 1
                c['bridge'] = prior['bridge'] if prior else bridge_id
                continue_track(c, prior, 'width', 'dw_dt')
                if c['streak'] == 3:
                    record('persistent_bridge', bridge=c['bridge'])
                chord.writerow(dict(step=step, time=t, **c))

            counts.writerow(dict(step=step, time=t, underresolved=sheet.underresolved,
                                 overlap=np.mean(sheet.tag[sheet.gas == 0] < 0), usable=int(usable),
                                 holes=len(holes), resolved_holes=sum(h['resolved'] for h in holes.values()),
                                 persistent_holes=sum(h['persistent'] for h in holes.values()),
                                 hole_area=sum(h['area'] for h in holes.values()), bridges=len(sections),
                                 resolved_bridges=sum(c['resolved'] for c in sections),
                                 persistent_bridges=sum(c['persistent'] for c in sections),
                                 min_width=min((c['width'] for c in sections), default=np.nan)))
            old, before, old_bridges = holes, sheet, sections
            previous_step, previous_time = step, t
    if before is None:
        raise ValueError('No complete geometry samples')
    return before, old_bridges


def draw(out, sheet, sections, limit):
    from rim_figures import (BLUE, OCHRE, TEAL, canvas, ordinate, panel, plt,
                             table, time_axes, trajectory)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    data = table(out/'topology_history.csv')
    t = data['us']
    pad = max(.02*(t[-1]-t[0]), .001)
    window = t[0]-pad, t[-1]+pad
    fig = canvas('Openings and liquid bridges in the projected sheet',
                 'Persistent candidates pass both resolution checks for three frames. Legends show counts at the final time.',
                 'Candidate counts describe projected topology only. Three-dimensional connectivity and convergence require separate checks.',
                 False)
    ax = panel(fig, 0, 0, f'Sheet at {t[-1]:.4g} µs')
    ax.grid(False)
    pic = np.zeros_like(sheet.gas)
    pic[sheet.gas == 0] = 1
    pic[(sheet.gas == 0) & (sheet.h < 2*sheet.dx)] = 2
    pic[sheet.gas > 1] = 3
    pic[sheet.unsafe] = 4
    palette = ['#ffffff', '#81c9c7', '#f4bc71', '#a11c4e', '#585271']
    extent = np.array([sheet.x[0], sheet.x[-1], sheet.y[0], sheet.y[-1]])
    extent += .5*sheet.pitch*np.array([-1, 1, -1, 1])
    ax.imshow(pic, extent=extent*1.e6, cmap=ListedColormap(palette), origin='lower',
              interpolation='nearest', vmin=0, vmax=4)
    for c in sections:
        d = .5*c['width']*np.array([-1, 1])
        ax.plot(c['x']*1.e6, c['y']*1.e6, 'o', ms=7, mfc='white', mec='k', mew=.8)
        ax.plot((c['x']+d*(1-c['axis']))*1.e6, (c['y']+d*c['axis'])*1.e6, color='k', lw=1.4)
    # Detached droplets and roundoff traces may sit far outside the sheet.
    x = sheet.x[(sheet.gas == 0).any(axis=0)]
    y = sheet.y[(sheet.gas == 0).any(axis=1)]
    radius = .54*(max(np.ptp(x), np.ptp(y))+sheet.pitch)*1.e6
    ax.set_xlim(.5e6*(x[0]+x[-1])+np.array([-radius, radius]))
    ax.set_ylim(.5e6*(y[0]+y[-1])+np.array([-radius, radius]))
    ax.set(xlabel='x (µm)', ylabel='y (µm)')
    labels = ['Sheet', 'H < 2Δ', 'Cavity', 'Ambiguous', 'Bridge cut']
    ax.legend(handles=[Patch(facecolor=c, label=name) for c, name in zip(palette[1:]+['k'], labels)],
              loc='center left', bbox_to_anchor=(1., .5), frameon=False, fontsize=9)
    ax = panel(fig, 0, 1, 'Sheet area below two cells')
    time_axes(ax, window, 'Area (%)')
    trajectory(ax, t, data['underresolved']*100, TEAL, 'o', False)
    ax.axhline(limit*100, color=OCHRE, ls='--', label=f'Cutoff  {limit*100:g}%')
    ordinate(ax, 100)
    ax.legend(frameon=False, loc='upper left')
    for col, name in enumerate(('holes', 'bridges')):
        ax = panel(fig, 1, col, 'Enclosed cavities' if not col else 'Liquid bridges')
        time_axes(ax, window, 'Count')
        for prefix, label, color, marker in [('', 'All', BLUE, 's'), ('resolved_', 'Local', OCHRE, '^'),
                                             ('persistent_', 'Persistent', TEAL, 'o')]:
            trajectory(ax, t, data[prefix+name], color, marker, False, True)
            ax.lines[-1].set_label(f"{label}  {data[prefix+name][-1]:.0f}")
        ordinate(ax, data[name].max(), integer=True)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.), borderaxespad=0,
                  frameon=False, fontsize=9, ncol=3)
    fig.savefig(out/'sheet_topology.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--base-dx', type=float, required=True, help='Root grid spacing in metres')
    parser.add_argument('--interval', type=int, required=True, help='Maximum step gap between frames')
    parser.add_argument('--max-underresolved', type=float, default=.1)
    parser.add_argument('--resume', type=Path, action='append', default=[])
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    final, cuts = analyze([args.run, *args.resume], args.out, args.base_dx,
                          args.interval, args.max_underresolved)
    if args.plot:
        draw(args.out, final, cuts, args.max_underresolved)
