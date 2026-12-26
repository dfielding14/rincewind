"""Turbulent heat and scalar transport on unequal spherical shells."""
import unittest

import jax
import numpy as np

from rincewind.physics import GAMMA
from rincewind.radial import centers, volumes
from rincewind.turbulence import Turbulence, diagnostics, mix


diagnose = jax.jit(diagnostics, static_argnums=6)
step = jax.jit(mix, static_argnums=8)


class TurbulentFlux(unittest.TestCase):
    def setUp(self):
        self.x = np.geomspace(1., 4., 25)
        self.r = centers(self.x)

    def test_isobaric_contact_mixes_conservatively(self):
        x, r = self.x, self.r
        T = np.where(r < 2., 8., .125)
        rho, v = 1/T, np.full_like(r, 3.)
        X = np.where(r < 2., .08, .004)
        mass = rho*volumes(x)
        model = Turbulence(seed=0., growth=0., decay=0., mixing=.2)
        d = diagnose(T, rho, v, X, x, r, model)
        np.testing.assert_array_equal(d["turbulent_mach2"], X)
        np.testing.assert_allclose(d["turbulent_diffusivity"], model.mixing*r*np.sqrt(GAMMA*T)*X)
        self.assertEqual(d["turbulent_blocked"].shape, x.shape)
        self.assertEqual(d["turbulent_power"].shape, x.shape)
        self.assertFalse(d["turbulent_blocked"][12])
        self.assertGreater(d["turbulent_power"][12], 0.)

        # Take a step much longer than the local diffusion time on the hot side.
        final, scalar, heat = step(T, rho, v, X, mass, x, r, 2., model)
        self.assertGreater(heat[12], 0.)
        self.assertGreater(scalar[12], X[12])
        for before, after in ((T, final), (X, scalar)):
            self.assertGreaterEqual(after.min(), before.min()*(1-1.e-12))
            self.assertLessEqual(after.max(), before.max()*(1+1.e-12))
            np.testing.assert_allclose(mass @ after, mass @ before, rtol=1.e-12)
        np.testing.assert_array_equal(np.asarray(heat)[[0, -1]], 0.)
        np.testing.assert_allclose(mass*(final-T)/(GAMMA-1), -np.diff(heat), atol=1.e-11)

    def test_opposed_gradients_seed_turbulence(self):
        x, r = self.x, self.r
        rho, p = r, 5.-r
        T, v, X = p/rho, np.zeros_like(r), np.zeros_like(r)
        model = Turbulence(mixing=0., decay=0.)
        d = diagnose(T, rho, v, X, x, r, model)
        np.testing.assert_allclose(d["turbulent_growth_rate"][1:-1], 1/rho[1:-1])
        for dt in (.1, 100.):
            final, scalar, heat = step(T, rho, v, X, rho*volumes(x), x, r, dt, model)
            self.assertTrue(np.all(scalar[1:-1] > 0.))
            self.assertLessEqual(scalar.max(), model.max_mach**2)
            np.testing.assert_allclose(final, T, rtol=1.e-14)
            np.testing.assert_array_equal(heat, 0.)

    def test_aligned_gradients_give_pure_decay(self):
        x, r = self.x, self.r
        T, rho, v, X = r, r, np.zeros_like(r), np.full_like(r, .04)
        dt, model = .75, Turbulence(mixing=0., decay=.7)
        d = diagnose(T, rho, v, X, x, r, model)
        np.testing.assert_array_equal(d["turbulent_growth_rate"], 0.)
        _, scalar, _ = step(T, rho, v, X, rho*volumes(x), x, r, dt, model)
        np.testing.assert_allclose(scalar, X*np.exp(-model.decay*dt*np.sqrt(GAMMA*T)/r), rtol=1.e-12)

    def test_moving_shocks_block_transport_in_both_directions(self):
        x, r = self.x, self.r
        model = Turbulence(seed=0., growth=0., decay=0., mixing=1.e8)
        # Mach 3, upstream sound speed 1. Across the jump rho triples, p
        # increases elevenfold, and the shock-frame speed falls from 3 to 1.
        for direction in (1, -1):
            for smeared in (False, True):
                post = (r < 2.).astype(float)
                if smeared:
                    post[11:14] = [.75, .5, .25]
                if direction < 0:
                    post = 1.-post
                rho, p = 1.+2.*post, .6+6.*post
                T, X = p/rho, .01+.04*post
                upstream = post == 0.
                faces = np.flatnonzero(np.diff(post))+1
                mask = None
                for speed in (0., 4., -4.):
                    with self.subTest(direction=direction, smeared=smeared, speed=speed):
                        v = speed+direction*(2.*post-3.)
                        d = diagnose(T, rho, v, X, x, r, model)
                        if mask is None:
                            mask = d["turbulent_blocked"]
                        np.testing.assert_array_equal(d["turbulent_blocked"], mask)
                        np.testing.assert_array_equal(mask[faces], True)
                        np.testing.assert_array_equal(d["turbulent_power"][faces], 0.)
                        final, scalar, heat = step(T, rho, v, X, rho*volumes(x), x, r, .03, model)
                        np.testing.assert_array_equal(heat[faces], 0.)
                        np.testing.assert_allclose(final[upstream], T[upstream], rtol=1.e-12)
                        np.testing.assert_allclose(scalar[upstream], X[upstream], rtol=1.e-12)

    def test_wind_mixes_only_between_both_shocks(self):
        x = np.geomspace(1., 4., 81)
        r = centers(x)
        i = np.arange(80)
        wind = (i < 40).astype(float)
        # Mach 3 shocks at faces 20 and 60. The common postshock pressure
        # and velocity leave a fourfold temperature jump at the contact.
        rho = np.repeat([.25, .75, 3., 1.], 20)
        p = np.repeat([.6, 6.6, 6.6, .6], 20)
        v = np.repeat([5., 1., 1., -1.], 20)
        # Both upstream regions have gradients even far beyond the shocks.
        T = p/rho*(1.+.003*np.maximum(abs(i-39.5)-24., 0.))
        X = .02+.0005*i
        model = Turbulence(seed=0., growth=0., decay=0., mixing=1.e8)

        def solve(T, rho, v, wind):
            mass = rho*volumes(x)
            d = diagnose(T, rho, v, X, x, r, model, wind=wind)
            final, scalar, heat = step(T, rho, v, X, mass, x, r, .03, model, wind=wind)
            return d["turbulent_power"], heat, mass*(final-T)/(GAMMA-1), scalar-X

        power, heat, change, dX = solve(T, rho, v, wind)
        upstream = (i < 20) | (i >= 60)
        outside = np.r_[0:21, 60:81]  # Include both shock faces.
        np.testing.assert_array_equal(power[outside], 0.)
        np.testing.assert_array_equal(heat[outside], 0.)
        np.testing.assert_array_equal(change[upstream], 0.)
        np.testing.assert_array_equal(dX[upstream], 0.)
        self.assertGreater(power[40], 0.)
        self.assertGreater(change[40:].sum(), 0.)
        np.testing.assert_allclose([change[40:].sum(), -change[:40].sum()], heat[40], rtol=1.e-10)

        # Cooling can produce a narrow density spike and pressure deficit
        # beside the contact. The weakly converging hot gas is far below
        # sonic relative to the shell. It should still mix into the shell.
        dense, cool, slow = rho.copy(), T.copy(), v.copy()
        dense[41], cool[41], slow[41] = 300., .003, .95
        power, heat, change, _ = solve(cool, dense, slow, wind)
        self.assertGreater(power[41], 0.)
        self.assertGreater(heat[40], 0.)
        np.testing.assert_array_equal(change[upstream], 0.)

        # The contact alone must not allow exchange with unshocked gas.
        for field in ("contact", "reverse shock", "forward shock"):
            with self.subTest(missing=field):
                if field == "contact":
                    result = solve(T, rho, v, np.zeros_like(wind))
                else:
                    # Extend the uniform downstream state up to the boundary.
                    index = np.maximum(i, 20) if field == "reverse shock" else np.minimum(i, 59)
                    result = solve(T[index], rho[index], v[index], wind)
                for value in result:
                    np.testing.assert_array_equal(value, 0.)

        # Replace the forward jump with weak compression spread over 20
        # shells. Without a localized front the upstream edge is unknown.
        j = np.minimum(i, 50)
        ramp = np.clip((i-50)/20., 0., 1.)
        result = solve(T[j]*(1.-.03*ramp), rho[j]*(1.-.05*ramp), v[j]-.09*ramp, wind)
        for value in result:
            np.testing.assert_array_equal(value, 0.)

    def test_isentropic_compression_cannot_replace_a_shock(self):
        # A smooth simple wave can satisfy the shock-frame Mach and
        # compression thresholds even though it contains no shock.
        x = np.linspace(1., 3., 81)
        s = (np.arange(40)+.5)/40
        density = 3*np.exp(-.5*(1.-np.cos(np.pi*s)))
        pressure = 6.6*(density/3)**GAMMA
        velocity = 1.+3*(np.sqrt(GAMMA*pressure/density)-np.sqrt(GAMMA*6.6/3))
        rho = np.r_[np.repeat([.25, .75], 20), density]
        p = np.r_[np.repeat([.6, 6.6], 20), pressure]
        v = np.r_[np.repeat([5., 1.], 20), velocity]
        wind = (np.arange(80) < 40).astype(float)
        X = np.full(80, .01)
        # Reflect the profile to test both prerequisites independently.
        for T, d, speed in ((p/rho, rho, v), ((p/rho)[::-1], rho[::-1], -v[::-1])):
            out = diagnose(T, d, speed, X, x, centers(x), Turbulence(), wind)
            self.assertTrue(out["turbulent_blocked"].all())
            np.testing.assert_array_equal(out["turbulent_power"], 0.)
            np.testing.assert_array_equal(out["turbulent_growth_rate"], 0.)
