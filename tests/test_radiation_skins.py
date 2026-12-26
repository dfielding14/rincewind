"""Independent equilibrium and conservation checks."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from rincewind.radiation import EV, M_H, Units, blackbody, free_free, groups
from rincewind.radiation.clouds import sphere_shielding
from rincewind.radiation.skins import hydrogen_skin, hydrogen_transport


def reference(diameter, sigma, flux, c):
    """Advance a beam in physical path length, alpha=n=sigma_max=1."""
    def fun(length, state):
        z = state[0]
        u = np.sum(sigma*flux*np.exp(-sigma*z))
        # Solve (1+c)*x^2+(u-c)*x-u = 0.
        root = np.sqrt((u-c)**2+4*(1+c)*u)
        x = 2*u/(root+u-c) if u > c else (root-u+c)/(2*(1+c))
        return np.r_[diameter*(1-x), 2*length*(-np.expm1(-sigma*z)),
                     1.5*(1-length**2)*np.array([x, x*x, x*(1-x)])]

    y = solve_ivp(fun, [0., 1.], np.zeros(4+len(sigma)), method="DOP853",
                  atol=1.e-13, rtol=1.e-12)
    assert y.success
    return y.y[1:, -1]


def setup():
    units = Units(1.e20, 1.e7, 1.4*M_H*1.e60)
    t = np.array([0., 1.])
    edges = np.tile([0., .45, 1.], (2, 1))
    volume = 4*np.pi/3*np.diff(edges[0]**3)
    q = np.tile([[1., 0., 1., 0.], [.5, 0., .75, 0.]], (2, 1, 1))
    cold = np.zeros((2, 2, 2, 5))
    fill = np.array([[.005, .01], [.005, 0.]])
    cold[..., 0] = fill*volume*(q[0, :, 2]/.015)
    cold[..., 4] = fill*volume*3/(4*np.pi*np.array([[.02], [.005]])**3)
    data = dict(t=t, edges=edges, q=q, cloud_temperature=.015, rsrc=.45,
                cold_classes=cold, shell_radiated=np.array([[0., 0.], [.1, .2]]),
                mix_shell_radiated=np.array([[0., 0.], [.3, .4]]))
    bins = groups(1)
    return data, units, bins, blackbody(bins, 4.e4, 1.e50)


class HydrogenSkinTests(unittest.TestCase):
    def test_dark_and_collisional_sphere(self):
        s = np.array([1., 0.1, 0.])
        d = np.geomspace(1.e-10, 1.e5, 20)
        for c in [0., .02]:
            p, x, x2, xy = hydrogen_skin(.5*d[None], np.ones_like(d), np.zeros((len(d), 3)), s, 1., c)
            tau = d[:, None]*s/(1+c)
            assert_allclose(p[0], 2/3*tau*sphere_shielding(tau), rtol=1.e-10)
            assert_allclose(x, c/(1+c), rtol=1.e-10)
            assert_allclose(x2, x**2, rtol=1.e-10)
            assert_allclose(xy, x*(1-x), rtol=1.e-10)

    def test_spectral_hardening_against_ivp(self):
        sigma = np.array([1., .1, .001, 0.])
        for d, q, c in [(2., .1, 0.), (5000., .4, .02), (5000., 1.5, .02), (100., .001, 1.)]:
            flux = np.array([.8, .19, .01, .7])*q*d
            ref = reference(d, sigma, flux, c)
            direct = hydrogen_skin([[.5*d]], [1.], flux[None], sigma, 1., c)
            assert_allclose(np.concatenate([a.ravel() for a in direct]), ref, rtol=2.e-7)
            prob, x, x2, xy = direct
            assert_allclose(1.5/d*(prob @ flux)+c*xy, x2, rtol=1.e-12)
            assert_allclose(x2+xy, x, rtol=1.e-12)

    def test_thin_and_saturated(self):
        prob, x, x2, xy = hydrogen_skin([[5.e-10]], [1.], [[.5]], [1.], 1.)
        assert_allclose(x, .5, rtol=1.e-9)
        assert_allclose(x2, .25, rtol=1.e-9)
        assert_allclose(prob, 1.e-9/3., rtol=1.e-9)
        prob, x, x2, xy = hydrogen_skin([[500.]], [1.], [[1.e12]], [1.], 1.)
        assert_allclose(x, 1., rtol=1.e-10)
        assert_allclose(prob, 2.e3/(3.e12), rtol=1.e-10)
        assert_allclose(xy, 1.e-12, rtol=1.e-8)

    def test_sharp_front_limit(self):
        # A monochromatic beam ionizes length q in diameter units.
        # Only chords shorter than q transmit photons in this limit.
        q = np.array([.1, .5, 1., 1.1, 3.])
        d = np.full(q.shape, 1.e6)
        prob, x, _, _ = hydrogen_skin(.5*d[None], np.ones_like(q), (q*d)[:, None], [1.], 1., order=128)
        assert_allclose(prob.ravel(), np.where(q < 1., 1-q*q/3., 2/(3*q)), rtol=1.e-5)
        m = np.minimum(q, 1.)
        assert_allclose(x.ravel(), (3*m-m**3)/2, rtol=2.e-4)

    def test_global_budgets(self):
        args = setup()
        for distributed in [False, True]:
            opts = dict(distributed=distributed, cooling=free_free, mixing=free_free, rtol=1.e-10)
            r = hydrogen_transport(*args, **opts)
            other = hydrogen_transport(*args, dark_start=True, **opts)
            assert_allclose(r["escaped"], other["escaped"], rtol=1.e-10)
            absorbed = r["hot_absorbed"].sum(1) + r["cold_absorbed"].sum((1, 2))
            assert_allclose(r["emitted"], r["escaped"] + absorbed, rtol=1.e-13)
            for p in ["hot", "cold"]:
                photo = r[p+"_absorbed"]
                assert_allclose(photo.sum((0, -1)) + r[p+"_collisional"], r[p+"_recombined"], rtol=1.e-10)
                assert_allclose(photo @ (r["energy"]*EV), r[p+"_heat"] + photo.sum(-1)*13.6*EV, rtol=1.e-13)
            self.assertTrue(np.all(r["cold_ionized_squared"] >= r["cold_ionized"]**2-1.e-10))
            self.assertTrue(np.all(r["cold_ionized_squared"] <= r["cold_ionized"]))
            self.assertEqual(r["cold_ionized"][1, 1], 0.)

    def test_failed_convergence_raises(self):
        with self.assertRaisesRegex(RuntimeError, "iterations"):
            hydrogen_transport(*setup(), maxiter=1)
        with self.assertRaisesRegex(RuntimeError, "order"):
            hydrogen_skin([[5.e3]], [1.], [[1.e3]], [1.], 1., order=4)

    def test_extreme_photon_rates(self):
        data, units, bins, stars = setup()
        data["cold_classes"][:, 1] *= 1.e-298
        for scale in [1.e-10, 1.e10]:
            r = hydrogen_transport(data, units, bins, scale*stars, cooling=None)
            self.assertLess(r["ion_balance"], 1.e-7)
        assert_allclose(r["cold_ionized"][0], 1., rtol=1.e-8)
        assert_allclose(r["cold_absorbed"].sum((0, -1)), r["cold_recombined"], rtol=1.e-8)
