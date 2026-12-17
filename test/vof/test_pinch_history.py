"""Synthetic nonperiodic z projections and independently reported 3D components."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'docs' / 'ins_vof'))
from pinch_history import analyze, records, unique_links
from rim_instability import analyze as extract


class PinchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def sample(self, waist=2.5, film=4., bridge=0., disappear=False, offset=0.,
               prior=False, skip=None, depth=5.):
        p = self.folder
        with (p/'geometry.csv').open('w') as geom, (p/'history.csv').open('w') as log, \
                (p/'fragments.csv').open('w') as frag:
            sections, volume, pieces = map(csv.writer, (geom, log, frag))
            sections.writerow('step,time,x,y,z,dx,thickness,kind,level,target'.split(','))
            volume.writerow('step,time,liquid_volume'.split(','))
            pieces.writerow('step,time,fragment,cells,volume,equivalent_radius,x,y,z,vx,vy,vz'.split(','))
            y, x = np.mgrid[-14:15, -14:35]
            for step in range(5):
                if step == skip:
                    continue
                h = film*(x*x + y*y <= 12**2)
                kind = (h > 0).astype(int)
                if step < 2:
                    arm = (x >= 11) & (x <= 25) & (abs(y) <= 1)
                    h[arm] = 4.
                    kind[arm] = 3
                    neck = (x == 17) & (y == 0)
                    h[neck] = 3.5 if step == 0 else waist
                    kind[neck] = 4
                if bridge:
                    h[(x > 12) & (x < 24) & (y == 0) & (h == 0)] = bridge
                separate = step >= 2 and (not disappear or step == 2)
                if separate:
                    h[(abs(x-(22+step)) <= 2) & (abs(y) <= 2)] = depth
                volume.writerow([step, step, h.sum()])
                for j, i in zip(*np.nonzero(h)):
                    sections.writerow([step, step, x[j, i], y[j, i], 0, 1,
                                       h[j, i], kind[j, i], 0, 0])
                size = 25*depth
                parent = h.sum() - (size if separate else 0)
                pieces.writerow([step, step, 1, int(parent), parent, np.cbrt(.75*parent/np.pi),
                                 0, 0, 0, 0, 0, 0])
                if separate or (step == 1 and prior):
                    pieces.writerow([step, step, 2, int(size), size, np.cbrt(.75*size/np.pi),
                                     22+step, 0, offset, 1, 0, 0])
        extract(p, p, base_dx=1.)
        analyze(p, p, base_dx=1.)
        return records(p/'pinch_history.csv'), records(p/'pinch_events.csv')

    def test_persistent_daughter(self):
        count, events = self.sample()
        self.assertEqual(count[0][0]['attached_necks'], '1')
        self.assertEqual(count[1][0]['thinning_necks'], '1')
        self.assertEqual(count[2][0]['new_events'], '1')
        self.assertEqual(list(events), [2])
        self.assertEqual(float(events[2][0]['confirmation_time']), 4)
        self.assertAlmostEqual(float(events[2][0]['diameter']), np.cbrt(750/np.pi))
        self.assertEqual(events[2][0]['size_resolved'], '0')

    def test_diameter_resolution(self):
        _, events = self.sample(depth=12.)
        self.assertEqual(events[2][0]['size_resolved'], '1')
        self.assertGreater(float(events[2][0]['min_diameter_cells']), 8.)

    def test_thin_sheet(self):
        count, events = self.sample(film=1.)
        self.assertEqual(count[2][0]['usable'], '0')
        self.assertFalse(events)

    def test_subcell_bridge(self):
        count, events = self.sample(bridge=.01)
        self.assertEqual(count[2][0]['fragments'], '1')
        self.assertEqual(count[2][0]['isolated'], '0')
        self.assertFalse(events)

    def test_required_evidence(self):
        for option in [dict(waist=3.5), dict(disappear=True), dict(prior=True),
                       dict(offset=20.), dict(skip=3)]:
            with self.subTest(option=option):
                self.assertFalse(self.sample(**option)[1])

    def test_exclude_ambiguous_matches(self):
        self.assertEqual(unique_links([1, 2], [1, 1, 2], lambda a, b: a == b), {1: 2})
        self.assertFalse(unique_links([1, 1], [1], lambda a, b: a == b))


if __name__ == '__main__':
    unittest.main()
