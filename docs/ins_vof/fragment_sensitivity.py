"""Compare three liquid-fraction thresholds on nonperiodic 3D Silo leaves.

python docs/ins_vof/fragment_sensitivity.py CASE_DIR output.csv \
    --binary /path/to/extract_vof_slice

Each row reports the number of face-connected components including the
largest by liquid volume. Of the remaining components, those occupying
at least eight actual AMR cells count as accepted. The volume share includes
all selected cells and uses the unthresholded history volume as denominator.
Changes in connectivity can reveal a poorly resolved liquid sheet.
"""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path

import numpy as np

from instability_figures import leaves


THRESHOLDS = (.1, .3, .5)


def face_neighbors(corners, widths):
    """Connect wet leaves on the integer lattice returned by leaves().

    Visit like-sized faces from the low side, and coarse-fine contacts
    from every finer subface. Aligned dyadic cell footprints guarantee
    that the fine face fits inside one coarse face. Indices never wrap.
    """
    occupied = {(w, *p): i for i, (p, w) in enumerate(zip(corners, widths))}
    if len(occupied) != len(corners):
        raise ValueError("Repeated liquid cell in Silo leaves")
    sizes = sorted(set(widths))
    neighbors = [[] for _ in corners]
    for i, (p, w) in enumerate(zip(corners, widths)):
        for size in sizes:
            if size < w:
                continue
            base = [x // size * size for x in p]
            for axis in range(3):
                # The lower face lies at p[axis], the upper at p[axis] + w.
                # Both cells must share that plane, including across blocks.
                for side in ((1,) if size == w else (-1, 1)):
                    face = p[axis] + (w if side > 0 else 0)
                    if face % size:
                        continue
                    q = base.copy()
                    q[axis] = face if side > 0 else face - size
                    j = occupied.get((size, *q))
                    if j is not None:
                        neighbors[i].append(j)
                        neighbors[j].append(i)
    return neighbors


def components(neighbors, fractions, volumes, threshold):
    """Flood the selected 3D cells. Never connect edge or corner contacts."""
    wet = (fractions >= threshold).tolist()
    parts = []
    for seed in range(len(wet)):
        if not wet[seed]:
            continue
        wet[seed] = False
        cells = [seed]
        for i in cells:
            for j in neighbors[i]:
                if wet[j]:
                    wet[j] = False
                    cells.append(j)
        parts.append((math.fsum(volumes[i] for i in cells), len(cells)))
    parts.sort(key=lambda pair: pair[0], reverse=True)
    accepted = sum(n >= 8 for _, n in parts[1:])
    discarded = len(parts[1:]) - accepted
    return len(parts), accepted, discarded, math.fsum(v for v, _ in parts)


def snapshot(binary, plot, total):
    """Read once, then reuse the sparse face graph for all three cutoffs."""
    _, pitch, low, scale, c = leaves(binary, plot)
    # The Silo reader reports the finest pitch in microns. History uses SI.
    dv = (pitch * 1.e-6 * scale)**3
    volume = np.sum(c, axis=(1, 2, 3)) @ dv
    if not math.isclose(volume, total, rel_tol=1.e-8):
        raise ValueError(f"Liquid volume in {plot} disagrees with history.csv")
    b, i, j, k = np.nonzero(c >= min(THRESHOLDS))
    fractions = c[b, i, j, k]
    volumes = fractions * dv[b]
    widths = scale[b]
    corners = low[b] + widths[:, None] * np.column_stack((i, j, k))
    neighbors = face_neighbors(corners.tolist(), widths.tolist())
    for threshold in THRESHOLDS:
        count, kept, dropped, selected = components(neighbors, fractions, volumes, threshold)
        yield threshold, count, kept, dropped, selected / total


def analyze(folder, binary):
    plots = sorted((int(p.stem[3:]), p) for p in folder.glob("plt*.silo")
                   if p.stem[3:].isdigit())
    if not plots:
        raise ValueError(f"No Silo snapshots in {folder}")
    with (folder / "history.csv").open(newline="") as stream:
        history = {int(r["step"]): (float(r["time"]), float(r["liquid_volume"]))
                   for r in csv.DictReader(stream)}
    fragments = folder / "fragments.csv"
    reference = Counter()
    if fragments.is_file():
        with fragments.open(newline="") as stream:
            reference.update(int(r["step"]) for r in csv.DictReader(stream))

    for step, plot in plots:
        if step not in history:
            raise ValueError(f"Missing step {step} in history.csv")
        time, total = history[step]
        if not math.isfinite(time) or not math.isfinite(total) or total <= 0:
            raise ValueError(f"Invalid time or liquid volume at step {step}")
        for threshold, count, kept, dropped, share in snapshot(binary, plot, total):
            if threshold == .5 and step in reference and count != reference[step]:
                raise ValueError(f"Step {step} has {count} components at C >= 0.5, "
                                 f"but fragments.csv reports {reference[step]}")
            yield step, time, threshold, count, kept, dropped, share


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    rows = list(analyze(args.case_dir, args.binary.resolve()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(("step", "time", "threshold", "components", "accepted",
                         "discarded", "volume_share"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
