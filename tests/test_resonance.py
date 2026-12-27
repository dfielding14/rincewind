"""Thin limits, photon accounts and sampling laws for one fluorescent pair."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import wofz

from rincewind.absorption import absorption
from rincewind.observables import Units
from rincewind.radiation.resonance import Pair, SI1260, SI1526, resonance
from rincewind.radiation.resonance import _Pump as Pump, _Wind as Wind, _capture as capture
from rincewind.radiation._scatter import atom_velocity, first, next_cloud, sample, to_boundary


def wind():
    return dict(edges=[[.5, 1., 2.]], q=[[[.01, 0., .01, 0.]]*2],
                cold_U=[[[.01, .01, 0., 0., 1.e4], [.03, .02, 0., 0., 3.e4]]],
                cloud_temperature=.01)


def shell(depth=1., hits=.1, sigma=0., speed=100., b=10.):
    return Wind(np.array([.6, 1.]), np.array([[hits]]), np.array([[depth]]),
                np.array([[speed]]), b, sigma, SI1260)


class Transfer(unittest.TestCase):
    def test_spectrum_and_accounts(self):
        run = wind()
        one = np.asarray(run["cold_U"])
        reverse = one.copy()
        reverse[..., 1] *= -1.
        run["cold_classes"] = np.stack([one, reverse], axis=1)
        run["cold_U"] = one + reverse
        opt = dict(units=Units(.5, 100, 1.e7), ion_per_h=[[3.e-6], [3.e-6]],
                   b_turb_kms=8., sigma_cl_kms=20., pair=SI1526, packets=5000,
                   pump_band_kms=(-500., 500.), damping=True, sigma_inst_kms=12.)
        edges = np.array([-95., -30., 0., 30., 95.])
        for extra in ({}, dict(aperture_kpc=.6, dust_tau=.8, dust_radius_kpc=1.2)):
            x = resonance(run, edges, **opt, **extra)
            np.testing.assert_allclose(x["direct"], x["direct"][::-1])
            np.testing.assert_allclose(x["flux"], 1.-x["direct"]+x["resonant"])
            width = np.diff(edges)
            A = x["absorbed_kms"]
            np.testing.assert_allclose(x["direct"] @ width+x["direct_outside_kms"], A)
            emitted = np.array([x["resonant"], x["fluorescent"]]) @ width
            np.testing.assert_allclose(emitted+x["outside_velocity_kms"], x["captured_kms"])
            np.testing.assert_allclose((x["captured_kms"]+x["outside_aperture_kms"]).sum()
                                       + x["dust_lost_kms"], A)
            self.assertTrue(np.all(x["stderr_kms"] > 0.))
        self.assertGreater(x["dust_lost_kms"], 0.)
        self.assertGreater(x["outside_aperture_kms"].sum(), 0.)
        x = resonance(run, edges, **opt, aperture_kpc=0.)
        self.assertEqual(x["captured_kms"].sum(), 0.)
        x = resonance(run, edges, **(opt | {"ion_per_h": 0.}))
        self.assertEqual(x["packets"], 0)
        self.assertEqual(x["absorbed_kms"], 0.)
        np.testing.assert_array_equal(x["flux"], 1.)

    def test_valid_inputs(self):
        for a, b in [(-1., 1.), (0., 0.), (np.nan, 0.)]:
            with self.assertRaises(ValueError):
                Pair(SI1260.line, 1265., a, b)
        opt = dict(units=Units(.5, 100, 1.e7), ion_per_h=1.e-6, pair=SI1260,
                   pump_band_kms=(-500., 500.))
        for change in [dict(dust_tau=1.), dict(packets=0), dict(ion_per_h=-1.),
                       dict(aperture_kpc=-1.), dict(max_order=0), dict(mode="bad")]:
            with self.assertRaises(ValueError):
                resonance(wind(), [-300., 300.], **(opt | change))

    def test_direct_absorption(self):
        run = wind()
        opt = dict(units=Units(.5, 100, 1.e7), ion_per_h=3.e-6,
                   b_turb_kms=8., sigma_cl_kms=26.)
        p = Pump(Wind.from_run(run, pair=SI1260, **opt))
        spec = absorption(run, [*p.v[[0, -1]]], line=SI1260.line, **opt)
        np.testing.assert_allclose(p.area, np.ptp(p.v)*(1.-spec["flux"][0]), rtol=1.e-8)
        np.testing.assert_allclose(p.depth, -np.expm1(-p.k.sum(0)), atol=1.e-14)
        self.assertEqual(p.captured(0.), 0.)
        self.assertEqual(p.captured(np.inf), p.area)
        empty = Pump(Wind.from_run(run, pair=SI1260, **(opt | {"ion_per_h": 0.})))
        self.assertEqual(empty.area, 0.)
        with self.assertRaises(ValueError):
            sample(empty, 10, 3)

    def test_thin_limit(self):
        w = shell(1.e-10, hits=1., sigma=14.)
        p = Pump(w)
        A = (w.tau*w.hits).sum() * 2./3.*np.sqrt(np.pi)*w.b
        np.testing.assert_allclose(p.area, A, rtol=1.e-8)
        lo, hi = w.edges
        # In the thin limit first absorptions are uniform in radius, not volume.
        for B in [.19, .6, .8, 1.]:
            ref = quad(lambda r: capture(r, B), lo, hi, points=[B])[0]/(hi-lo)
            np.testing.assert_allclose(p.captured(B)/A, ref, rtol=1.e-8)
        s = sample(p, 45000, 8227)
        self.assertLess(abs(s["area"]/A-1.), .025)
        self.assertEqual(max(s["order"]), 1)
        self.assertLess(abs(s["star"].mean()-SI1260.p), .009)
        var = 100**2/3 + w.b**2/2 + w.sigma**2
        np.testing.assert_allclose(np.mean(s["v"]**2), var, rtol=.025)
        self.assertLess(abs(s["v"].mean()), 1.5)
        incident = first(np.random.default_rng(837), p, 20000)[-2]
        np.testing.assert_allclose(incident.mean(), -100., atol=.6)

    def test_opaque_poisson(self):
        # Independent oblique ray from the far side through the cavity and
        # two stationary populations. Nonzero geometric hits can transmit.
        rng = np.random.default_rng(2718)
        w = replace(shell(), hits=np.array([[.4], [.6]]), tau=np.array([[.6], [5.]]),
                    speed=np.zeros((2, 1)))
        count = 40000
        pos = np.tile([.4, 0., -.65], (count, 1))
        n = np.tile([0., 0., 1.], (count, 1))
        loc = np.zeros_like(n)
        v, tau = np.zeros((2, count))
        idx = next_cloud(rng, w, np.arange(count), pos, n, loc, np.zeros_like(n), tau, v)
        loss = np.array([quad(lambda x: 2*x*(-np.expm1(-t*x)), 0., 1.)[0]
                         for t in w.tau.ravel()])
        path = .65 + np.sqrt(1.-.4**2) - 2.*np.sqrt(.6**2-.4**2)
        dep = w.hits.ravel()*loss*path/.4
        np.testing.assert_allclose(len(idx)/count, -np.expm1(-dep.sum()), atol=.012)
        np.testing.assert_allclose(np.mean(tau[idx] == 5.), dep[1]/dep.sum(), atol=.015)
        self.assertTrue(np.all(np.linalg.norm(loc[idx], axis=1) <= 1.))
        self.assertEqual(len(idx), len(np.unique(idx)))

    def test_inner_shadow_and_clipped_pump(self):
        # Two identical adjacent layers. Compute the foreground screening
        # independently of the transmission grid and first-event sampling.
        w = replace(shell(), edges=np.array([.6, .8, 1.]), hits=np.array([[2., 2.]]),
                    tau=np.array([[250., 250.]]), speed=np.array([[100., 100.]]))
        band = (-127., -93.)
        def removed(v, layers):
            t = 250.*np.exp(-((v+100.)/10.)**2)
            k = 2.*quad(lambda x: 2*x*(-np.expm1(-t*x)), 0., 1.)[0]
            return -np.expm1(-layers*k)
        inner, area = [quad(removed, *band, args=(i,))[0] for i in (1, 2)]
        for n in (16, 32):
            p = Pump(w, band, samples_per_b=n)
            np.testing.assert_allclose(p.shell, [inner, area-inner], rtol=.001)
        pos, _, _, _, _, v, estimate = first(np.random.default_rng(629), p, 20000)
        np.testing.assert_allclose(estimate, area, rtol=.03)
        np.testing.assert_allclose(np.mean(pos[:, 2] < .8), inner/area, atol=.012)
        self.assertTrue(np.all((band[0] <= v) & (v <= band[1])))

    def test_conditional_voigt(self):
        rng = np.random.default_rng(21)
        for a, x in ((.003, -2.), (.003, 3.), (.003, 10.), (1.e-6, 4.)):
            # E(u | x) = -H'(a,x)/(2 H(a,x)); follows by integration by parts.
            z = x + 1j*a
            H = wofz(z)
            ref = (z*H).real/H.real
            u = atom_velocity(rng, np.full(40000, x), a)
            np.testing.assert_allclose(u.mean(), ref, atol=5*u.std()/np.sqrt(len(u)))

    def test_many_scatterings_and_bounds(self):
        w = shell(130., hits=2., sigma=20.)
        p = Pump(w)
        f = w.pair.p
        s = sample(p, 40000, 711, dust_radius=1.5)
        first_hit = sample(p, 40000, 711, mode="single")
        self.assertLess(abs(s["area"]/p.area-1.), .025)
        self.assertGreater(s["order"].mean(), 3.)
        self.assertGreater(s["ncloud"].mean(), 1.1)
        np.testing.assert_allclose(s["star"].mean(), f*s["order"].mean(), atol=.03)
        for B in (.3, .6, .8, np.inf):
            a = p.captured(B)/p.area
            captured = s["impact"] < B
            F = (captured & s["star"]).mean()
            R = (captured & ~s["star"]).mean()
            np.testing.assert_allclose((first_hit["impact"] < B).mean(), a, atol=.015)
            self.assertGreaterEqual(F+.012, f*a)
            self.assertGreaterEqual(F+.012, f/(1-f)*R)
            self.assertLessEqual(F+R, 1.-f*(1.-a)+.012)
            if B == np.inf:
                self.assertAlmostEqual(R+F, 1.)
        v = s["v"][s["star"]]
        self.assertLess(abs(v.mean()), 5*v.std()/len(v)**.5)
        # The velocity bound holds in expectation with matching angular and
        # frequency kernels. Account for sampling fluctuation in each bin.
        for dust in (0., 1.):
            bins = np.arange(-180., 181., 20.)
            z = np.exp(-dust*s["extra"])*(s["star"]-f)
            diff = np.histogram(s["v"], bins, weights=z)[0]
            err = np.sqrt(np.histogram(s["v"], bins, weights=z*z)[0])
            self.assertTrue(np.all(diff >= -5*err))
        self.assertTrue(np.all(s["extra"] >= 0))

    def test_cloud_control_and_dust(self):
        # A single reflection from the far side of a uniform dust sphere at
        # r=.2 adds .4 to the direct path; forward scattering adds nothing.
        n = np.array([[0., 0., 1.]])
        np.testing.assert_allclose(to_boundary(.2*n, -n, 1.)-to_boundary(.2*n, n, 1.), .4)
        p = Pump(shell(depth=80., hits=.5))
        s = sample(p, 20000, 987, mode="single", dust_radius=1.5)
        self.assertEqual(s["ncloud"].max(), 1)
        z = np.exp(-s["extra"])
        self.assertLess(z @ s["v"]/z.sum(), -10.)
        s = sample(p, 20000, 987, mode="cloud")
        self.assertEqual(s["ncloud"].max(), 1)
        self.assertGreater(s["order"].mean(), 2.)
        self.assertGreater(s["v"][~s["star"]].mean(), 10.)
        with self.assertRaisesRegex(RuntimeError, "trapped"):
            sample(p, 100, 345, max_order=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
