"""Check escape, heat supply and numerical accuracy in the three-stream test."""
import unittest

import numpy as np

from .drift import drag, release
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


if __name__ == "__main__":
    unittest.main()
