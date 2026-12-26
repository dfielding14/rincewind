"""Envelope tests, including transfer through a resolved cloud wind."""
import unittest

import numpy as np

from .steady import Wind, HERE, load_hosts
from .flux import Flux
from .mass_bound import depth_envelope, scale_prior


class BoundTest(unittest.TestCase):
    def test_monotonicity(self):
        shell = dict(
            hits=np.array([2.0]),
            u=np.array([300.0]),
            zc=np.array([0.7]),
            dnh=np.array([1.0e20]),
            nh_c=np.array([50.0]),
        )
        coarse = depth_envelope(shell, 2.0, 30.0, 20.0, dv=8.0)
        fine = depth_envelope(shell, 2.0, 30.0, 20.0, dv=4.0)
        masses = np.linspace(-5.0, 5.0, 11)
        upper = np.array([coarse(m) for m in masses])
        self.assertTrue(np.all(np.diff(upper) <= 1.0e-10))
        self.assertTrue(np.all([fine(m) <= coarse(m) + 1.0e-10 for m in masses]))

    @unittest.skipUnless(
        (HERE / "references/cooling.npz").exists(), "Prepare the cooling table first"
    )
    def test_poisson_transfer(self):
        h = load_hosts()["J1416+1223"]
        w = Wind(h, law="fb22", sizemax=100.0)
        x = np.array([-1.1, -0.95, 4.6, 100.0])
        logp, _ = scale_prior(w)
        self.assertTrue(np.isfinite(logp(x[None, :])).all())
        depth = depth_envelope(w.radial(x), x[2], x[3], 19.5)
        for b in (8.0, 20.0, 40.0):
            model = Flux(
                w,
                np.array([-300.0]),
                np.array([1193]),
                b=b,
                sigma_inst=19.5,
                dv=1.0,
                bin_width=200.0,
                blends=True,
            )
            y = np.r_[x, (1.0 - x[2]) / 3.0, 0.0]
            y[3] = np.sqrt(x[3] ** 2 - b * b / 2.0)
            deficit = 1.0 - model.predict(y)[0, 0]
            self.assertLessEqual(deficit, depth(1.0))


if __name__ == "__main__":
    unittest.main()
