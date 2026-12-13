"""Analytic and synthetic tests for the ins_vof postprocessing on PBS."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "ins_vof"))
from rim_instability import components, harmonics, outer_boundary, project, radial_profiles, satellites, strands


class SheetTests(unittest.TestCase):
    def test_amplitude_phase_and_angular_gaps(self):
        theta = np.arange(384) * np.pi / 192
        radius = 120 + 3*np.cos(6*theta - .35) - 2*np.sin(10*theta)
        mean, coeff, coverage = harmonics(theta, radius, 16)
        self.assertAlmostEqual(mean, 120)
        self.assertEqual(coverage, 1)
        expected = np.zeros((16, 2))
        expected[5] = 3*np.array([np.cos(.35), np.sin(.35)])
        expected[9, 1] = -2
        np.testing.assert_allclose(coeff, expected, atol=1.e-12)
        radius[:2] = np.nan
        self.assertAlmostEqual(np.linalg.norm(harmonics(theta, radius, 16)[1][5]), 3, delta=.01)
        radius[:16] = np.nan
        self.assertTrue(np.isnan(harmonics(theta, radius, 16)[1]).all())
        radius[:] = np.nan
        self.assertTrue(np.isnan(harmonics(theta, radius, 16)[0]))

    def test_contact_and_layer_volume(self):
        mask = np.eye(4, dtype=bool)
        self.assertEqual(len(np.unique(components(mask))), 5)
        self.assertEqual(len(np.unique(components(mask, True))), 2)
        layers = np.array([[0., 0., 2., 4., 1., 0.], [1.5, -.5, 1., 2., 2., 1.],
                           [1.5, -.5, 1., 1., 4., 0.]])
        _, _, h, kind, dx, pitch = project(layers, 2.)
        self.assertEqual(h.sum()*pitch**2, 19.)
        self.assertEqual(kind[0, -1], -1)
        self.assertEqual(dx[0, -1], 2.)

    def test_projected_edge_independent_of_other_levels(self):
        theta = np.arange(384) * np.pi/192
        edge = 2 / np.maximum(abs(np.cos(theta)), abs(np.sin(theta)))
        for size in (4, 8, 16):
            x = (np.arange(size) + .5)*4/size - 2
            radius = outer_boundary(x, x, np.ones((size, size), bool), 4/size, 0., 0., theta)
            np.testing.assert_allclose(radius, edge, atol=1.e-12)

    def test_raised_rim_excludes_detached_object(self):
        x = np.arange(-80., 81.)
        r = np.hypot(x[:, None], x)
        theta = np.arange(384) * np.pi / 192
        film = np.where(r < 42, 2., 0.)
        h = np.maximum(film, np.sqrt(np.maximum(0., 36 - 4*(r-42)**2)))
        h[80, 145:156] = 5
        kind = (r < 45).astype(int)
        kind[(r > 40) & (r < 44)] = 2
        width = np.ones_like(h)
        cx, cy, main, _, front, ridge = radial_profiles(x, x, h, kind, width, 1., theta)
        self.assertLess(abs(cx) + abs(cy), 1.e-11)
        self.assertFalse(main[80, 148])
        self.assertLess(front.max(), 47.)
        self.assertGreater(np.isfinite(ridge).mean(), .95)
        self.assertAlmostEqual(np.nanmean(ridge), 42., delta=.35)

    def test_two_radial_cores(self):
        x = np.arange(-80., 81.)
        radius = np.hypot(x[:, None], x)
        h = 3.*(radius < 42)
        kind = (h > 0).astype(int)
        for col in (slice(9, 40), slice(121, 152)):
            h[79:82, col] = 3.
            kind[79:82, col] = 3
        kind[80, 25] = 4
        kind[47, 78:82] = 3
        front = np.full(384, 42.)
        found = list(strands(x, x, h > 0, radius, front, h, kind, np.ones_like(h), 1., 0., 0.))
        self.assertEqual(len(found), 2)

    def test_parent_and_satellite_threshold(self):
        with TemporaryDirectory() as name:
            p = Path(name)
            (p/'fragments.csv').write_text(
                'step,time,fragment,cells,volume,equivalent_radius\n'
                '0,0,1,200,1e-13,3e-5\n'
                '1,1e-6,1,160,8e-14,2.8e-5\n'
                '1,1e-6,2,8,1e-14,1.3e-5\n'
                '1,1e-6,3,7,1e-15,6.2e-6\n')
            satellites(p, p, 8)
            with (p/'satellite_history.csv').open() as data:
                counts = list(csv.DictReader(data))
            with (p/'satellites.csv').open() as data:
                drops = list(csv.DictReader(data))
            self.assertEqual([r['accepted'] for r in counts], ['0', '1'])
            self.assertEqual(counts[-1]['discarded'], '1')
            self.assertEqual(len(drops), 2)
            self.assertAlmostEqual(float(drops[0]['diameter']), 26.e-6)


if __name__ == '__main__':
    unittest.main()
