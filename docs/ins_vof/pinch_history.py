"""Look for resolved radial neck thinning followed by persistent separation.

Run after rim_instability.py, with synchronous geometry and fragment outputs:
python pinch_history.py CASE_DIR ANALYSIS_DIR --base-dx 1.6e-5

Nonperiodic z projection only. All CSVs use SI units. An event brackets the
loss of connectivity between recorded frames, without inferring a singular
pinch time. The filters deliberately reject ambiguous branches and overlaps.
"""
import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from rim_instability import components, project


@dataclass
class Neck:
    position: np.ndarray
    direction: np.ndarray
    length_to_tip: float
    thickness: float
    dx: float


@dataclass
class Drop:
    fragment: int
    position: np.ndarray
    velocity: np.ndarray
    diameter: float
    cells: int
    spacing: float = np.nan


@dataclass
class Frame:
    step: int
    time: float
    underresolved: float
    ligaments: int
    necks: list
    fragments: list
    isolated: list


def records(path):
    groups = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            groups.setdefault(int(row['step']), []).append(row)
    return groups


def fragment(row):
    return Drop(int(row['fragment']), np.array([float(row[k]) for k in 'xyz']),
                np.array([float(row['v'+k]) for k in 'xyz']),
                2*float(row['equivalent_radius']), int(row['cells']))


def observations(folder, analysis, base_dx):
    """Stream one projection at a time, ignoring extra geometry-only plots."""
    history = records(folder/'history.csv')
    fragments = records(folder/'fragments.csv')
    rims = records(analysis/'rim_history.csv')
    profiles = records(analysis/'rim_profile.csv')
    cores = records(analysis/'ligaments.csv')
    with (folder/'geometry.csv').open(newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = [header.index(k) for k in ('x', 'y', 'dx', 'thickness', 'kind', 'level', 'z')]
        for step, group in groupby(reader, lambda r: int(r[0])):
            if step not in fragments:
                continue
            t = float(history[step][0]['time'])
            rim = rims[step][0]
            parts = fragments[step]
            if (int(parts[0]['fragment']) != 1 or float(rim['time']) != t or
                    any(float(p['time']) != t for p in parts)):
                raise ValueError(f'Inconsistent output at step {step}')
            arms = cores.get(step, [])
            drops = [fragment(p) for p in parts[1:]]
            frame = Frame(step, t, float(rim['underresolved']), len(arms), [], drops, [])
            # There is no possible local evidence of pinch-off on this frame.
            if not drops and (not arms or not float(rim['neck_area_m2'])):
                yield frame
                continue
            data = np.asarray(list(group), dtype=float)
            if not np.all(data[:, 1] == t):
                raise ValueError(f'Geometry time mismatch at step {step}')
            rows = data[:, cols]
            x, y, h, tag, width, pitch = project(rows[:, :6], base_dx)
            if not np.isclose(h.sum()*pitch**2, float(history[step][0]['liquid_volume']),
                              rtol=1.e-7, atol=0):
                raise ValueError(f'Liquid volume mismatch at step {step}')
            i = np.rint((rows[:, 0]-x[0])/pitch).astype(int)
            j = np.rint((rows[:, 1]-y[0])/pitch).astype(int)
            labels = components(h > .05*width)
            weights = np.bincount(labels.ravel(), weights=h.ravel())
            main = labels == 1 + np.argmax(weights[1:])

            # A resolved path must connect the waist to the sheet interior.
            # A single subcell bridge in projection cannot meet this test.
            if arms and float(rim['neck_area_m2']):
                thick = components(main & (tag >= 0) & (h >= 2*width))
                body = 1 + np.argmax(np.bincount(thick.ravel())[1:]) if thick.any() else -1
                mask = (rows[:, 4] == 4) & (thick[j, i] == body)
                center = np.array([float(rim['center_x']), float(rim['center_y'])])
                xy = rows[:, :2]-center
                for arm in arms:
                    phi = float(arm['azimuth'])
                    direction = np.array([np.cos(phi), np.sin(phi)])
                    r = xy @ direction
                    side = xy @ np.array([-direction[1], direction[0]])
                    near = np.flatnonzero(mask & (abs(side) <= .5*float(arm['core_width']))
                                          & (r >= float(arm['inner_radius'])-.5*pitch)
                                          & (r <= float(arm['outer_radius'])+.5*pitch))
                    if not len(near):
                        continue
                    n = near[np.argmin(rows[near, 3])]
                    # The outer envelope limits how far the daughter can be
                    # from this waist. Use the sample nearest the arm angle.
                    profile = profiles[step]
                    tip = float(profile[round(len(profile)*phi/(2*np.pi)) % len(profile)]['front'])
                    if tip > r[n]:
                        frame.necks.append(Neck(rows[n, [0, 1, 6]], direction,
                                                tip-r[n], rows[n, 3], width[j[n], i[n]]))
            if drops:
                # The 3D C>=0.5 component must also own a distinct projected
                # island even when all recorded traces of liquid are kept.
                islands = components(h > 0, diagonal=True)
                parent = set(islands[main])
                volume = np.bincount(islands.ravel(), weights=h.ravel())*pitch**2
                dx = np.zeros(len(volume))
                np.maximum.at(dx, islands.ravel(), width.ravel())
                ambiguous = set(islands[tag < 0])
                occupants = {}
                for drop in drops:
                    a, b = np.rint((drop.position[:2]-[x[0], y[0]])/pitch).astype(int)
                    if 0 <= a < len(x) and 0 <= b < len(y):
                        occupants.setdefault(islands[b, a], []).append(drop)
                for label, members in occupants.items():
                    if not label or label in parent or label in ambiguous or len(members) != 1:
                        continue
                    drop = members[0]
                    share = np.pi*drop.diameter**3/(6*volume[label])
                    if (drop.cells >= 32 and drop.diameter >= 4*dx[label]
                            and .8 <= share <= 1 + 1.e-7):
                        drop.spacing = dx[label]
                        frame.isolated.append(drop)
            yield frame


def unique_links(left, right, matches):
    """Keep only one-to-one associations. Indices are local to one frame."""
    links = [(i, j) for i, a in enumerate(left) for j, b in enumerate(right) if matches(a, b)]
    if not links:
        return {}
    first = np.bincount([i for i, _ in links])
    second = np.bincount([j for _, j in links])
    return {i: j for i, j in links if first[i] == second[j] == 1}


def follows(a, b, dt):
    # The IDs in fragments.csv are volume ranks and may change at every step.
    return (.75 <= (b.diameter/a.diameter)**3 <= 1.25 and
            np.linalg.norm(a.position + dt*a.velocity - b.position) <= .5*a.diameter)


def same_neck(a, b):
    return (a.direction @ b.direction > .95 and
            np.linalg.norm(a.position-b.position) <= a.thickness)


def daughter(neck, drop, dt):
    delta = drop.position - dt*drop.velocity - neck.position
    along = delta[:2] @ neck.direction
    transverse = delta.copy()
    transverse[:2] -= along*neck.direction
    return (0 < along <= neck.length_to_tip + neck.dx and
            np.linalg.norm(transverse) <= max(neck.thickness, .5*drop.diameter))


def analyze(folder, analysis, base_dx, max_underresolved=.1, interval=None):
    """Require two attached and three separated observations, without gaps."""
    if not np.isfinite(base_dx) or base_dx <= 0 or not 0 <= max_underresolved <= 1:
        raise ValueError('Invalid root pitch or underresolved area bound')
    frames = list(observations(folder, analysis, base_dx))
    if not frames:
        raise ValueError('No synchronized geometry and 3D fragment observations')
    if interval is None:
        interval = frames[1].step-frames[0].step if len(frames) > 1 else 1
    if interval <= 0:
        raise ValueError('Observation interval must be positive')
    if any(a.time >= b.time or a.step >= b.step for a, b in zip(frames, frames[1:])):
        raise ValueError('Observation times and steps must increase')
    with (analysis/'neck_history.csv').open('w') as necks, \
            (analysis/'pinch_history.csv').open('w') as counts, \
            (analysis/'pinch_events.csv').open('w') as events:
        waist, history, event = (csv.writer(f, lineterminator='\n') for f in (necks, counts, events))
        waist.writerow('step,time,x,y,z,thickness,dx,cells'.split(','))
        history.writerow('step,time,underresolved,usable,ligaments,attached_necks,thinning_necks,fragments,isolated,new_events'.split(','))
        event.writerow('step,time,last_attached_time,confirmation_time,neck_x,neck_y,neck_z,previous_thickness,last_thickness,fragment,diameter,x,y,z,min_diameter_cells,size_resolved'.split(','))
        usable = [f.underresolved <= max_underresolved for f in frames]
        shrinking = []
        for k, frame in enumerate(frames):
            for n in frame.necks:
                waist.writerow([frame.step, frame.time, *n.position, n.thickness, n.dx,
                                n.thickness/n.dx])
            pairs = {}
            if k and usable[k-1] and usable[k] and frame.step-frames[k-1].step <= interval:
                previous = frames[k-1].necks
                matched = unique_links(previous, frame.necks, same_neck)
                for i, j in matched.items():
                    a, b = previous[i], frame.necks[j]
                    if a.thickness-b.thickness >= .25*max(a.dx, b.dx):
                        pairs[i] = j
            shrinking.append(pairs)
        for k, f in enumerate(frames):
            count = 0
            if (2 <= k < len(frames)-2 and shrinking[k-1] and all(usable[k:k+3])
                    and all(frames[u].step-frames[u-1].step <= interval for u in range(k, k+3))):
                old, prev, _, nxt, last = frames[k-2:k+3]
                dt = f.time-prev.time
                new = [d for d in f.isolated if not any(follows(p, d, dt) for p in prev.fragments)]
                born = unique_links(prev.necks, new, lambda n, d: daughter(n, d, dt))
                middle = unique_links(new, nxt.isolated, lambda a, b: follows(a, b, nxt.time-f.time))
                end = unique_links(nxt.isolated, last.isolated,
                                   lambda a, b: follows(a, b, last.time-nxt.time))
                for before, after in shrinking[k-1].items():
                    if after not in born or middle.get(born[after]) not in end:
                        continue
                    drop, neck = new[born[after]], prev.necks[after]
                    if any(same_neck(neck, n) for n in f.necks):
                        continue
                    # Distinguish a tracked separation from a daughter
                    # sufficiently resolved for a diameter distribution.
                    second = middle[born[after]]
                    track = drop, nxt.isolated[second], last.isolated[end[second]]
                    cells = min(d.diameter/d.spacing for d in track)
                    event.writerow([f.step, f.time, prev.time, last.time, *neck.position,
                                    old.necks[before].thickness, neck.thickness, drop.fragment,
                                    drop.diameter, *drop.position, cells, int(cells >= 8)])
                    count += 1
            history.writerow([f.step, f.time, f.underresolved, int(usable[k]), f.ligaments,
                              len(f.necks), len(shrinking[k]), len(f.fragments), len(f.isolated), count])


def draw(analysis, max_underresolved):
    """Show tracked daughters separately from single-frame fragments."""
    from rim_figures import (INK, MUTED, BLUE, TEAL, OCHRE, canvas, panel, plt,
                             ordinate, time_axes, trajectory, table)
    info = table(analysis/'pinch_history.csv')
    events = table(analysis/'pinch_events.csv')
    t = info['us']
    end = max(1.e-6, t.max())
    window = -.015*end, 1.015*end
    fig = canvas("From attached ligaments to detached drops",
                 "Two attached frames must show thinning. A separated daughter must persist for three frames.",
                 "Diameters use the first detached frame. The histogram requires at least eight cells across the drop in all three frames.",
                 False)
    ax = panel(fig, 0, 0, "Main sheet area thinner than two cells")
    time_axes(ax, window, "Fraction (%)")
    trajectory(ax, t, info['underresolved']*100, TEAL, 'o', False)
    ax.axhline(max_underresolved*100, color=OCHRE, ls='--', lw=1.3,
               label=f'Event cutoff  {100*max_underresolved:g}%')
    ordinate(ax, 100)
    ax.legend(loc='upper left', frameon=False)
    for r, c, title, series in [
            (0, 1, 'Attached structures',
             [('ligaments', 'Ligaments'), ('attached_necks', 'Necks'), ('thinning_necks', 'Thinning')]),
            (1, 0, 'Separation counts per frame',
             [('fragments', 'Fragments'), ('isolated', 'Isolated'), ('new_events', 'Tracked')])]:
        ax = panel(fig, r, c, title)
        time_axes(ax, window, 'Count')
        high = 0
        for (key, name), color, mark in zip(series, (BLUE, OCHRE, TEAL), ('s', '^', 'o')):
            high = max(high, trajectory(ax, t, info[key], color, mark, False, discrete=True))
            ax.lines[-1].set_label(name)
        ordinate(ax, high, integer=True)
        ax.legend(ncol=3, frameon=False, fontsize=9, loc='lower center',
                  bbox_to_anchor=(.5, .99), borderaxespad=0)
    ax = panel(fig, 1, 1, 'Tracked daughter diameters')
    d = events['diameter'][events['size_resolved'] == 1]*1.e6
    if len(d):
        ax.hist(d, bins=min(15, int(np.ceil(np.sqrt(len(d))))), color=TEAL, rwidth=.9)
        ax.set(xlabel='Equivalent diameter (µm)', ylabel='Events')
    else:
        ax.set_axis_off()
        for y, label, color in ((.58, f"{len(events['step'])} tracked separations", INK),
                                (.41, "No diameter met the resolution criterion", MUTED)):
            ax.text(.5, y, label, color=color, ha='center', transform=ax.transAxes, fontsize=11)
    fig.savefig(analysis/'pinch_history.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_dir', type=Path)
    parser.add_argument('analysis_dir', type=Path)
    parser.add_argument('--base-dx', required=True, type=float, help='Root pitch in metres')
    parser.add_argument('--max-underresolved', type=float, default=.10,
                        help='Reject frames above this main-sheet area fraction below two cells')
    parser.add_argument('--interval', type=int, help='Maximum steps between paired observations')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    analyze(args.case_dir, args.analysis_dir, args.base_dx, args.max_underresolved, args.interval)
    if args.plot:
        draw(args.analysis_dir, args.max_underresolved)
