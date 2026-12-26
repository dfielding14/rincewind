"""Cooling-flow normalization, matched controls and restart in a variable area."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rincewind.bubble import bubble, compare, halo_cooling
from rincewind.geometry import Flared, Fluted, from_run
from rincewind.inflow import sonic_flow
from rincewind.refine import refine


def tube(factor):
    return Fluted(1., factor, 2.5, .2, omega=2*np.pi)


class TubeInflow(unittest.TestCase):
    def test_critical_point(self):
        # Independent shooting in ln |v| and ln T, with regular derivatives
        # from the critical eigenvector of the desingularized ODE. The third
        # case puts the sonic point in the curved part of the sigmoid.
        cooling = halo_cooling(-2/3)
        for sonic, model, expected in [(10., tube(1.5), 67.7531049492),
                                       (.1, tube(.75), .549599765376),
                                       (2.25, tube(1.08), 11.9067731869),
                                       (2.75, tube(1.08), 17.14041605),
                                       (10., Flared(1., 4.), 5.4800271087)]:
            with self.subTest(sonic=sonic, model=model):
                profile, mdot = sonic_flow(.05, 100., 1., sonic, cooling, geometry=model)
                np.testing.assert_allclose(mdot, expected, rtol=5.e-8)
                rho, v, p = profile([sonic, 100.]).T
                self.assertAlmostEqual(v[0]**2, 5*p[0]/(3*rho[0]), places=10)
                self.assertAlmostEqual(.5*v[1]**2+2.5*p[1]/rho[1], 1., places=6)
                r = np.array([.07, .5, 1.2, 2.23, 2.48, 2.63, 5., 20., 60.])
                rho, v, p = profile(r).T
                np.testing.assert_allclose(-rho*v*model.area(r), mdot, rtol=1.e-12)
                dx = 2.e-5
                lo = profile(r*np.exp(-dx)).T
                hi = profile(r*np.exp(dx)).T
                _, dv, dp = (hi-lo)/(2*dx)
                np.testing.assert_allclose(v*dv+dp/rho, -1., atol=1.e-5)
                dT = (hi[2]/hi[0]-lo[2]/lo[0])/(2*dx)
                hot = p/rho > 1.001*cooling.cutoff
                heat = v*(v*dv+2.5*dT+1.)
                np.testing.assert_allclose(heat[hot], -(r*rho*cooling(p/rho))[hot], rtol=1.e-4)

    def test_invalid_branches(self):
        for sonic, model, message in [(1., tube(.75), "slope"), (2.5, tube(.2), "increasing"),
                                      (10., tube(.5), "heating"), (10., Flared(1., 3.15), "heating")]:
            with self.assertRaisesRegex(ValueError, message):
                sonic_flow(.05, 100., 1., sonic, halo_cooling(-2/3), geometry=model)
        # A very narrow expansion in radius compresses gas falling inward
        # faster than radiation at the floor can remove the work.
        with self.assertRaisesRegex(ValueError, "available cooling"):
            sonic_flow(.05, 100., 1., 20., halo_cooling(.5), geometry=Fluted(1., 5., 2., .02, omega=2.))

    def test_control_and_restart(self):
        model = Flared(1., 4.)
        options = dict(n=32, end=.01, frames=1, geometry=model)
        control = bubble(10., 0., 8., **options)
        np.testing.assert_allclose(control["q"][-1], control["q"][0], rtol=1.e-10, atol=1.e-12)
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)/"parent"
            wind = bubble(10., 10., 8., **options, checkpoint=parent)
            self.assertEqual(from_run(wind), model)
            self.assertAlmostEqual(wind["injection"][2], 10*control["inflow"])
            compare(wind, control)
            with self.assertRaisesRegex(ValueError, "geometry"):
                compare(wind, dict(control, geometry_scale=3.))
            finer = refine(parent/"00001.npz", n=64, end=.012, frames=1, checkpoint=Path(tmp)/"child")
            self.assertEqual(from_run(finer), model)
            np.testing.assert_allclose(finer["U"][0].reshape(32, 2, 4).sum(1), wind["U"][-1], rtol=1.e-12)
            np.testing.assert_allclose(finer["residual"], 0., atol=1.e-9)
