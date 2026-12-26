"""Check escape, heat supply and numerical accuracy in the three-stream test."""
import unittest

import numpy as np

from .drift import drag, release
from .drift_check import silicon_limit
from .steady import HERE


class Drag(unittest.TestCase):
    def test_signed_moments(self):
        self.assertEqual(drag(-3, 0), (3, -9))
        self.assertEqual(drag(0, 0), (0, 0))
        self.assertAlmostEqual(drag(0, 1)[0], np.sqrt(8 / np.pi))
        for d in (0.00001, 0.1, 30):
            mean, axial = drag(d, -1)
            self.assertEqual(drag(-d, 1), (mean, -axial))


@unittest.skipUnless((HERE / "references/cooling.npz").exists(), "Prepare the Wiersma table first")
class Release(unittest.TestCase):
    def test_heat_and_condensation(self):
        on = release()
        off = release(heat=False, samples=32)
        self.assertEqual(on["stop"], "heat")
        self.assertEqual(off["stop"], "packing")
        self.assertAlmostEqual(on["distance_pc"], 0.01750, places=5)
        self.assertAlmostEqual(off["distance_pc"], 0.12843, places=5)
        self.assertLess(off["mass"][1], 0.1 * on["mass"][1])
        self.assertGreater(off["mass"][2], on["mass"][2])
        np.testing.assert_allclose(off["mass"], off["profile"]["mass"][:, -1])
        self.assertGreater(off["profile"]["speed"][0, -1], off["profile"]["speed"][0, 0])
        for state in (on, off):
            self.assertGreater(state["upper_41"], state["light_41"])
            self.assertLess(state["upper_41"], 0.034)
            np.testing.assert_allclose(state["error"], 0.0, atol=1e-7)

    def test_front_reaches_edge(self):
        for area in (0.0, 0.03):
            state = release(area=area, heat=False)
            fine = release(area=area, heat=False, rtol=1e-10)
            self.assertEqual(state["stop"], "separation")
            self.assertAlmostEqual(state["lag"], 1.0, places=7)
            self.assertGreater(state["speed"][1], state["speed"][2])
            self.assertLess(state["distance_pc"], 1.0)
            self.assertLess(state["upper_41"], 0.21)
            np.testing.assert_allclose(state["upper_41"], fine["upper_41"], rtol=1e-5)
            np.testing.assert_allclose(state["error"], 0.0, atol=1e-7)

    def test_uv_lower_limit(self):
        wind = release(area=0.0, heat=False, samples=81)
        observed, floor = silicon_limit(wind)
        self.assertAlmostEqual(observed, 0.43164, places=4)
        self.assertAlmostEqual(floor, 0.98974, places=4)
        self.assertGreater(silicon_limit(wind, damping=False)[1], floor)
        self.assertAlmostEqual(silicon_limit(wind, alt=True)[1], floor)

    def test_changing_temperature(self):
        wind = release(
            area=0.03,
            heat=False,
            packed=0.8,
            samples=41,
            log_temp=5.25,
            abundance=0.288,
            cold_rate=0.83,
            nfrag=1000,
        )
        p = wind["profile"]
        self.assertAlmostEqual(p["temp_w"], 10**5.25)
        self.assertAlmostEqual(p["mass"][1, 0] / p["mass"][2, 0], 9 / 10**1.25)
        self.assertAlmostEqual(p["metal"][1, 0], 0.288)
        np.testing.assert_allclose(wind["error"], 0.0, atol=1.0e-7)


if __name__ == "__main__":
    unittest.main()
