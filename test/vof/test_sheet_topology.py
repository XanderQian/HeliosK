"""Analytic z projections for liquid bridges, hole events and restarted histories."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'docs' / 'ins_vof'))
from sheet_topology import analyze, bridges, openings, projection


def columns(h, scale=1):
    """Uniform depth slabs on one or two levels with a common origin."""
    j, i = np.nonzero(h)
    pitch = np.full(len(i), 1./scale)
    level = np.full(len(i), int(np.log2(scale)))
    return np.column_stack(((i+.5)*pitch, (j+.5)*pitch, pitch, h[j, i], h[j, i] > 0,
                            level, np.zeros(len(i)), .5*h[j, i]))


def pair():
    h = np.full((36, 48), 4.)
    h[12:24, 10:22] = 0
    h[12:24, 26:38] = 0
    return h


def write(folder, samples, legacy=False):
    folder.mkdir(exist_ok=True)
    with (folder/'history.csv').open('w') as log, (folder/'geometry.csv').open('w') as geom:
        totals, data = csv.writer(log), csv.writer(geom)
        totals.writerow(['step', 'time', 'liquid_volume'])
        header = 'step,time,x,y,z,dx,thickness,kind,level,target,half_span'.split(',')
        data.writerow(header[:-1] if legacy else header)
        for step, rows in samples:
            totals.writerow([step, step*1.e-6, np.sum(rows[:, 2]**2*rows[:, 3])])
            for x, y, dx, h, tag, lev, z, span in rows:
                row = [step, step*1.e-6, x, y, z, dx, h, tag, lev, lev, span]
                data.writerow(row[:-1] if legacy else row)


class TopologyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def records(self, stem):
        with (self.folder/(stem+'.csv')).open() as stream:
            return list(csv.DictReader(stream))

    def test_two_holes_and_exact_bridge(self):
        for h in (pair(), pair().T):
            sheet = projection(columns(h), 1.)
            holes = openings(sheet)
            self.assertEqual(len(holes), 2)
            for hole in holes.values():
                self.assertEqual(hole['resolved'], 1)
                self.assertEqual(hole['area'], 144.)
                self.assertEqual(hole['perimeter'], 48.)
                self.assertAlmostEqual(hole['radius'], 12./np.sqrt(np.pi))
            cuts = bridges(sheet, holes)
            self.assertEqual(len(cuts), 1)
            self.assertEqual(cuts[0]['resolved'], 1)
            self.assertEqual(cuts[0]['width'], 4.)
            self.assertEqual(cuts[0]['section_area'], 16.)

    def test_exterior_and_rim(self):
        h = pair()
        h[0:12, 10:18] = 0
        sheet = projection(columns(h), 1.)
        holes = openings(sheet)
        self.assertEqual(len(holes), 1)
        cuts = bridges(sheet, holes)
        self.assertTrue(any(c['a'] == 1 and c['b'] > 1 and c['width'] == 4 for c in cuts))
        h = np.ones((20, 20))*4
        np.fill_diagonal(h[:11, :11], 0.)
        self.assertFalse(openings(projection(columns(h), 1.)))

    def test_isthmus_and_single_drop(self):
        h = np.ones((36, 48))*4
        self.assertFalse(bridges(projection(columns(h), 1.), {}))
        h[12:24, :22] = 0
        h[12:24, 26:] = 0
        rows = columns(h)
        rows[rows[:, 1] > 24, 4] = 2
        cuts = bridges(projection(rows, 1.), {})
        self.assertEqual(len(cuts), 1)
        self.assertEqual((cuts[0]['a'], cuts[0]['b']), (1, 1))
        self.assertEqual(cuts[0]['film_rim'], 1)

    def test_layer_ambiguity_and_residual_line(self):
        rows = columns(pair())
        # Co-located projections from distinct axial layers on the lip.
        extra = rows[(rows[:, 0] == 22.5) & (rows[:, 1] == 16.5)].copy()
        extra[:, 6] += 16.
        displaced = rows.copy()
        displaced[displaced[:, 0] > 22., 6] = 16.
        h = pair()
        h[12:24, 16] = .01
        for sample in (np.vstack((rows, extra)), displaced, columns(h)):
            sheet = projection(sample, 1.)
            holes = openings(sheet)
            self.assertEqual(len(holes), 2)
            self.assertEqual(sum(item['resolved'] for item in holes.values()), 1)
            self.assertFalse(any(b['resolved'] for b in bridges(sheet, holes)))

    def test_sparse_sampling_and_thin_edge(self):
        for depth, steps in [(4., (0, 1, 3)), (1., (0, 1, 2))]:
            write(self.folder, [(i, columns(pair()*(depth/4))) for i in steps])
            analyze([self.folder], self.folder, 1., 1)
            last = self.records('topology_history')[-1]
            self.assertEqual(last['holes'], '2')
            self.assertEqual(last['persistent_holes'], '0')
            self.assertEqual(last['persistent_bridges'], '0')
            self.assertEqual(last['usable'], str(int(depth >= 2)))

    def test_growth_merge_split_and_exterior(self):
        initial = np.full((36, 48), 4.)
        small = pair()
        big = pair()
        big[11:25, 9:22] = 0
        merged = big.copy()
        merged[12:24, 22:26] = 0
        opened = big.copy()
        opened[0:12, 10:22] = 0
        samples = [initial, small, small, big, merged, big, opened]
        write(self.folder, [(step, columns(h)) for step, h in enumerate(samples)], legacy=True)
        analyze([self.folder], self.folder, 1., 1)
        events = [r['event'] for r in self.records('topology_events')]
        self.assertEqual(events.count('appeared_over_sheet'), 2)
        self.assertEqual(events.count('persistent_hole'), 2)
        self.assertEqual(events.count('persistent_bridge'), 1)
        for key in ('merge', 'bridge_to_merge', 'split', 'exterior_overlap'):
            self.assertEqual(events.count(key), 1)
        growth = max(float(r['dr_dt']) for r in self.records('holes') if r['step'] == '3')
        self.assertAlmostEqual(growth, (np.sqrt(14*13)-12)/np.sqrt(np.pi)*1.e6)

    def test_restart_replaces_future_and_coarse_fine_overlap(self):
        initial, branch = self.folder/'first', self.folder/'next'
        coarse = columns(pair())
        fine = columns(pair().repeat(2, 0).repeat(2, 1), scale=2)
        write(initial, [(0, coarse), (1, fine), (2, columns(np.full_like(pair(), 4.)))])
        write(branch, [(1, fine), (2, coarse)])
        analyze([initial, branch], self.folder, 1., 1)
        counts = self.records('topology_history')
        self.assertEqual([row['step'] for row in counts], ['0', '1', '2'])
        self.assertEqual(counts[-1]['persistent_holes'], '2')
        self.assertEqual(counts[-1]['persistent_bridges'], '1')
        write(branch, [(1, columns(np.full_like(pair(), 4.)))])
        with self.assertRaisesRegex(ValueError, 'restart'):
            analyze([initial, branch], self.folder, 1., 1)

    def test_volume_guard(self):
        write(self.folder, [(0, columns(pair()))])
        (self.folder/'history.csv').write_text('step,time,liquid_volume\n0,0,1\n')
        with self.assertRaisesRegex(ValueError, 'volume'):
            analyze([self.folder], self.folder, 1., 1)


if __name__ == '__main__':
    unittest.main()
