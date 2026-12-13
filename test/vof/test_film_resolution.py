"""Analytic checks for layer resolution and time matching in film_resolution."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "ins_vof"))
from film_resolution import frames, measure
from amr_figures import frames as plot_frames, project as plot_projection


def regions(rows, base=16., fine=1.):
    return {r["region"]: r for r in measure(np.asarray(rows, dtype=float), base, fine)}


class FilmResolutionTests(unittest.TestCase):
    def test_forecast_keeps_measured_thickness_and_level(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "geometry.csv"
            header = "step,time,x,y,z,dx,thickness,kind,level,target,half_span,predicted_thickness\n"
            path.write_text(header + "4,1,1,1,2,2,4,1,3,5,2,3.25\n"
                            + "4,1,1,1,8,2,3,2,3,6,2,2.75\n"
                            + "4,1,2.5,0.5,2,1,1,1,4,6,1,1\n")
            _, _, columns = next(plot_frames(path, "z", forecast=True))
            _, h, delta, levels = plot_projection(columns)
            self.assertEqual(h[0, 0], 7.e6)
            self.assertEqual(delta[0, 0], 1.e6)
            self.assertEqual(levels[0, 0], 3)
            self.assertEqual(delta[0, 2], 0.)
            _, _, ordinary = next(plot_frames(path, "z"))
            self.assertEqual(plot_projection(ordinary)[2][0, 0], 2)
            path.write_text(header + "4,1,1,1,2,2,4,1,3,5,2,5\n")
            with self.assertRaises(ValueError):
                list(plot_frames(path, "z", forecast=True))

    def test_weighting_thresholds_and_tails(self):
        # x, y, projected spacing, H, kind, coarsest level, target
        stats = regions([[1., 1., 2., 8., 1, 3, 4],
                         [2.5, .5, 1., 1.5, 1, 4, 4],
                         [2.5, 1.5, 1., 2., 2, 4, 4],
                         [3.5, .5, 1., .03, 0, 4, 4],
                         [4.5, .5, 1., 2., 0, 4, 4]])
        self.assertEqual(stats["tails"]["sections"], 1)
        self.assertAlmostEqual(stats["all"]["volume_m3"], 37.53)
        main = stats["main"]
        self.assertEqual(main["sections"], 3)
        self.assertEqual(main["area_m2"], 6.)
        self.assertEqual(main["volume_m3"], 35.5)
        self.assertAlmostEqual(main["area_lt2"], 1/6)
        self.assertAlmostEqual(main["area_lt4"], 2/6)
        self.assertAlmostEqual(main["volume_lt2"], 1.5/35.5)
        self.assertAlmostEqual(main["volume_lt4"], 3.5/35.5)
        self.assertAlmostEqual(main["area_pending"], 4/6)
        self.assertEqual(main["cells_p10"], 1.5)
        self.assertEqual(main["cells_p50"], 4.)
        self.assertEqual(stats["film"]["area_L4_plus"], .2)
        self.assertEqual(stats["rim"]["area_fine"], 1.)
        self.assertTrue(np.isnan(stats["neck"]["area_fine"]))
        self.assertEqual(stats["neck"]["sections"], 0)

    def test_thickness_goals_use_strict_cutoffs(self):
        stats = regions([[.5, .5, 1., 6., 1, 4, 4],
                         [1.5, .5, 1., 8., 2, 4, 4],
                         [2.5, .5, 1., 10., 4, 4, 5]])
        self.assertEqual(stats["film"]["area_lt6"], 0.)
        self.assertAlmostEqual(stats["main"]["area_lt8"], 1/3)
        self.assertAlmostEqual(stats["main"]["volume_lt10"], 14/24)

    def test_separate_layers_and_actual_axial_width(self):
        # Projected pitch 1 cannot stand in for coarsest spacing 2.
        stats = regions([[.5, .5, 1., 3., 1, 3, 4],
                         [.5, .5, 1., 1., 2, 4, 4],
                         [1.5, .5, 1., 5., 2, 4, 4]])
        self.assertEqual(stats["overlap"]["sections"], 2)
        self.assertEqual(stats["main"]["sections"], 1)
        self.assertEqual(stats["main"]["volume_m3"], 5.)
        self.assertEqual(stats["film"]["cells_min"], 1.5)
        self.assertEqual(stats["film"]["area_fine"], 0.)
        self.assertEqual(stats["overlap"]["volume_lt2"], 1.)
        self.assertEqual(stats["all"]["volume_m3"], 9.)

    def test_physical_spacing_is_independent_of_level_number(self):
        stats = regions([[0., 0., 2., 6., 2, 4, 5]], base=32.)
        self.assertEqual(stats["rim"]["area_L4_plus"], 1.)
        self.assertEqual(stats["rim"]["area_fine"], 0.)
        self.assertEqual(stats["interior"]["cells_p10"], 3.)

    def test_no_wet_component_or_invented_rim(self):
        stats = regions([[0., 0., 1., .01, 0, 4, 4]])
        self.assertEqual(stats["all"]["area_lt2"], 1.)
        self.assertEqual(stats["main"]["sections"], 0)
        self.assertTrue(np.isnan(stats["interior"]["cells_min"]))
        self.assertTrue(np.isnan(stats["rim"]["volume_lt2"]))

    def test_partial_frame_is_only_ignored_at_end_of_live_run(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "history.csv").write_text("step,time,liquid_volume\n0,0,3\n1,1,3\n2,2,3\n")
            path = folder / "geometry.csv"
            with path.open("w") as stream:
                table = csv.writer(stream)
                table.writerow("step,time,x,y,z,dx,thickness,kind,level,target".split(","))
                table.writerow([0, 0, 0, 0, 0, 1, 3, 1, 4, 4])
                table.writerow([1, 1, 0, 0, 0, 1, 2, 1, 4, 4])
            data = list(frames(folder, live=True))
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0][2].shape, (1, 7))
            with self.assertRaises(ValueError):
                list(frames(folder, live=False))
            with path.open("a") as stream:
                stream.write("2,2,0,0,0,1,3,1,4,4\n")
            with self.assertRaises(ValueError):
                list(frames(folder, live=True))


if __name__ == "__main__":
    unittest.main()
