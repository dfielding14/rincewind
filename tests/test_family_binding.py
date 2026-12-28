"""Separation work, pressure response and exposure up to gravitational arrest."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.clouds import Clouds, Sizes
from rincewind.radhydro import families, gravity


SIGMA = 1.e5
MASS = 3.2e35


def wind(displaced=False):
    sizes = Sizes([MASS, MASS/8.], [1., 0.])
    clouds = Clouds(0., 0., sizes, 1.e10, f_mix=0., f_cool=0., step_fraction=.5)
    m = rh.Medium(clouds=clouds, cloud_ions=(1., 0.), interface_light=False,
                  internal=rh.CloudTurbulence(SIGMA), breakup=rh.FamilyBreakup(binding="escape"))
    if displaced:
        m = replace(m, layers=2, response=.35, implicit=True, displacement=rh.Displacement(1.e24))
    w = rh.Wind([0., 1.e20, 2.e20], 1.e20, rh.hydrogen([15., 20.]),
                medium=m, self_light=False, annuli=4, change=.5)
    seed = rh.CloudSeed([[6.e-22 if displaced else 1.e-23], [0.]], 0., 100.)
    return w, w.initial(1.e3, 500., ions=[1., 0.], clouds=seed)


class TestFamilyBinding(unittest.TestCase):
    def test_concentrated_core(self):
        # Check both radial moments and the angular average independently.
        edges = np.array([0., .1, .7, 1.])
        volume = 4.*np.pi/3.*np.diff(edges**3)
        weights = np.array([.6, .3, .1])
        u, du = np.polynomial.legendre.leggauss(64)
        u, du = (1.+u)/2., du/2.
        W = moment = inner = 0.
        for a, b, m in zip(edges[:-1], edges[1:], weights):
            r = a+(b-a)*u
            dm = 3.*m*r**2*(b-a)*du/(b**3-a**3)
            W += gravity.G*np.sum((inner+m*(r**3-a**3)/(b**3-a**3))*dm/r)
            moment += np.sum(dm*r**2)
            inner += m
        h2 = .875**2/((2./3.)*.75*moment)
        fraction = 1.-np.sum(du/np.sqrt(1.+h2*(1.-u**2)))
        for mode, expected in (("escape", .75*W), ("stretch", .75*W*fraction)):
            cost = gravity.separation(7., 7., 7.*volume, weights, 2., .875, mode)
            assert_allclose(cost, expected, rtol=2.e-13)

    def test_cost_and_pressure(self):
        with self.assertRaises(ValueError):
            rh.FamilyBreakup(binding=True)
        step = jax.jit(families.advance, static_argnames="model")
        for displaced in (False, True):
            w, s = wind(displaced)
            model = w.options.medium
            if displaced:
                # Redistribute the motions at fixed layer energy. The
                # cooler layer should pay the larger share per gram.
                K = s.medium.cloud_K
                exchange = .5*K.min(-1)
                K = K.at[..., 0].add(exchange).at[..., 1].add(-exchange)
                s = s._replace(medium=s.medium._replace(cloud_K=K))
            p = w.phases(s)
            R = float(p["cloud_radius"][0, 0])
            cost = .6*gravity.G*MASS/R*.75
            t = .875*R/np.sqrt(2.*(SIGMA**2-cost))
            extra, *_ = step(w.grid(s), s.U, s.ions, s.medium, model, 0., t)
            after = s._replace(medium=extra)
            a = w.phases(after)
            expected = .5*s.medium.cold[0, :, 0].sum()*cost
            assert_allclose(w.transfers(after)["separation_work"], expected, rtol=1.e-12)
            assert_allclose(extra.cold[1, :, 0], .5*s.medium.cold[0, :, 0], rtol=1.e-12)
            # Releasing into an occupied stream only charges the newcomers.
            half, *_ = step(w.grid(s), s.U, s.ions, s.medium, model, 0., t/2.)
            both, *_ = step(w.grid(s), s.U, s.ions, half, model, t/2., t/2.)
            assert_allclose(both.cloud_K, extra.cloud_K, rtol=2.e-12)
            assert_allclose(both.cold, extra.cold, rtol=2.e-12)
            for key in ("energy", "internal_energy"):
                assert_allclose(w.residuals(after)[key]/expected, 0., atol=2.e-10)
            if displaced:
                with self.assertRaises(ValueError):
                    replace(model, response=None)
                assert_allclose(a["cloud_radius"][1], R/2.)
                assert_allclose(a["filling"], p["filling"])
                assert_allclose(a["temperature"][:, 3:], p["temperature"][:, 1:3])
                assert_allclose(extra.cloud_K[1], .5*K[0]*(1.-cost/(1.5*SIGMA**2)))
                self.assertTrue(np.all(a["cloud_pressure_ratio"][:, 2:] < 1.))
                assert_allclose(w.profile(after)["total_pressure"], w.profile(s)["total_pressure"])
            else:
                self.assertTrue(np.all(a["cloud_radius"][1] < R/2.))
                assert_allclose(a["temperature"][:, 2]/100.,
                                (a["density"][:, 2]/p["density"][:, 1])**(2./3.))
                self.assertGreater(w.transfers(after)["internal_work"], 0.)

    def test_decay_halts_opening(self):
        w, s = wind()
        R = float(w.phases(s)["cloud_radius"][0, 0])
        cost = .6*gravity.G*MASS/R*.75
        stop = (SIGMA/np.sqrt(cost)-1.)*2.*R/(np.sqrt(3.)*SIGMA)
        g = np.sqrt(1.-cost/SIGMA**2)
        x = 1.67834699001666*np.sqrt(8./3.)*(np.arctanh(g)-g)/.875
        exact = (1.+x)*np.exp(-x)
        errors = []
        for n in (16, 32):
            after = s
            for i in range(1, n+1):
                after = w.advance(after, stop*i/n)
            survive = after.medium.cold[0, :, 0]/s.medium.cold[0, :, 0]
            errors.append(np.max(np.abs(survive-exact)))
        self.assertLess(errors[1], .002)
        self.assertGreater(errors[0]/errors[1], 2.5)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"families.npz"
            w.save(after, path)
            resumed = w.resume(path)
        assert_array_equal(after.medium.separation_work, resumed.medium.separation_work)
        end = w.advance(resumed, 1.5*stop)
        assert_allclose(end.medium.opening, after.medium.opening, rtol=1.e-7)
        expected = end.medium.cold[1, :, 0].sum()*cost
        assert_allclose(end.medium.separation_work, expected, rtol=2.e-12)
        for key in ("energy", "internal_energy"):
            assert_allclose(w.residuals(end)[key]/expected, 0., atol=1.e-9)
