"""Cooling-flow gravity, sonic regularity and the varying force in the cold core."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_bvp

from rincewind.physics import GAMMA as g
from rincewind.radhydro import cooling_flow, hydrogen
from study.halo_flow import build
from study.halo_potential import NFWStars
from study.halo_scales import FB, Halo
from study.halo_budget import halo_budget


H = Halo(1.e12)
R, V = H.r200, H.v200
RS, INNER = .01*R, .0005*R
LOSS = 1.e-22  # erg cm³/s per n_H²
CURVE = ([1.e4, 1.e8], [LOSS, LOSS])


class GravityTests(unittest.TestCase):
    def test_normalization_and_derivatives(self):
        model = NFWStars(H)
        assert_allclose(model.mass_fractions(R), [.97, .03])
        assert_allclose(model.mass_fractions(model.half_mass_ratio*R)[1], .015)
        assert_allclose(model.potential(R), -V**2)
        assert_allclose(model.speed2(R), V**2)
        dr = 1.e-5
        r = R*np.geomspace(.0005, 2., 50)
        lo, hi = r*np.exp(-dr), r*np.exp(dr)
        slope = (model.potential(hi)-model.potential(lo))/(2*dr)
        assert_allclose(slope, model.speed2(r), rtol=1.e-8)
        force_slope = (model.speed2(hi)-model.speed2(lo))/(2*dr)
        assert_allclose((force_slope-model.speed2_slope(r))/V**2, 0., atol=1.e-8)
        shell = (np.array(model.mass_fractions(hi))-model.mass_fractions(lo))*R/(hi-lo)
        assert_allclose(shell, model.mass_slopes(r), rtol=1.e-7, atol=1.e-11)

    def test_isothermal_halo(self):
        class Flat:
            potential = H.potential

            def speed2(self, r):
                return V**2

            def speed2_slope(self, r):
                return 0.

        plasma = hydrogen()
        default, rate = cooling_flow(INNER, R, V, RS, plasma, CURVE)
        explicit, other = cooling_flow(INNER, R, V, RS, plasma, CURVE, gravity=Flat())
        r = np.geomspace(INNER, R, 175)
        assert_allclose(rate, other, rtol=1.e-10)
        assert_allclose(default(r), explicit(r), rtol=1.e-8)

    def test_composite_cooling_flow(self):
        plasma, model = hydrogen(), NFWStars(H)
        flow, rate = cooling_flow(INNER, R, V, RS, plasma, CURVE, gravity=model)
        r = np.r_[INNER, RS, R]
        d, u, p = flow(r).T
        assert_allclose(-4*np.pi*r**2*d*u, rate)
        assert_allclose(g*p[1]/d[1], u[1]**2)
        assert_allclose(.5*u[2]**2 + g/(g-1)*p[2]/d[2], -model.potential(R))
        lam = plasma.nuclei[0]**2*LOSS
        sonic = 4*np.pi*RS*u[1]**2*(2*u[1]**2-model.speed2(RS))/((g-1)*lam)
        assert_allclose(sonic, rate, rtol=1.e-9)

        # Check both equations away from the floor and through the sonic point.
        r = RS*np.array([.8, .95, 1., 1.7, 10., 80.])
        step = 3.e-6
        lo, hi = flow(r*np.exp([[-step], [step]]))
        rho, v, _ = flow(r).T
        kinetic = (hi[:, 1]**2-lo[:, 1]**2)/(4*step)
        dp = (hi[:, 2]-lo[:, 2])/(2*step*rho)
        dh = g/(g-1)*(hi[:, 2]/hi[:, 0]-lo[:, 2]/lo[:, 0])/(2*step)
        assert_allclose(kinetic + dp, -model.speed2(r), rtol=2.e-6)
        assert_allclose(kinetic + dh + model.speed2(r), -r*rho*lam/v, rtol=2.e-6)

        # Isothermal continuation conserves kinetic + potential + theta ln(rho).
        r = RS*np.geomspace(.05, .08, 25)
        rho, v, p = flow(r).T
        theta = p[0]/rho[0]
        assert_allclose(p/rho, theta, rtol=1.e-12)
        energy = v**2/2 + model.potential(r) + theta*np.log(rho/rho[0])
        assert_allclose(energy, energy[0], rtol=2.e-10)

    def test_composite_halo_driver(self):
        net, gravity = hydrogen(), NFWStars(H, stellar_fraction=.02)
        wind, state, meta = build(H, net, .01, "dark", gravity=gravity, cells=32)
        grid = wind.grid(state)
        assert_allclose(grid.phi, gravity.potential(grid.center))
        init, rate = cooling_flow(meta["edge"][0], R, V, RS, net, gravity=gravity)
        assert_allclose(meta["mdot"], rate)
        assert_allclose(meta["outer"], init(R))
        self.assertEqual(meta["stellar_fraction"], .02)
        with self.assertRaisesRegex(ValueError, "same halo"):
            build(Halo(1.e11), net, .01, "dark", gravity=gravity)

    def test_gas_and_stellar_budget(self):
        model = NFWStars(H)
        r = np.geomspace(INNER, R, 4097)
        halo_mass, stars = model.mass_fractions(r)
        density = .1 * H.mass / R * model.mass_slopes(r)[0] / (4*np.pi*r**2)
        gas = np.column_stack((density, np.full_like(r, -V), density * V**2))
        b = halo_budget(H, r, gas, gravity=model)
        assert_allclose(b["extended_shell_fraction"], .1)
        assert_allclose(b["total_mass"][-1], H.mass)
        expected = (.1 * (halo_mass - halo_mass[0]) + stars) / FB
        assert_allclose(b["gas_plus_stars_fraction"], expected, rtol=2.e-6)

    def test_retry_after_failed_exterior_solve(self):
        args = (INNER, R, V, RS, hydrogen(), CURVE)
        model = NFWStars(H)
        name = "rincewind.radhydro.inflow.solve_bvp"
        with patch(name, wraps=solve_bvp) as solve:
            original, rate = cooling_flow(*args, gravity=model)
            solve.assert_called_once()

        # Emulate exhausting the mesh for the first Newton seed.
        failed = SimpleNamespace(success=False, p=[.82])

        def retry(fun, bc, x, y, p, **kw):
            if p == [.82]:
                return failed
            self.assertEqual(p, [1.])
            return solve_bvp(fun, bc, x, y, p, **kw)

        with patch(name, side_effect=retry) as solve:
            profile, other = cooling_flow(*args, gravity=model)
            self.assertEqual(solve.call_count, 2)
        r = np.geomspace(INNER, R, 75)
        assert_allclose(other, rate, rtol=1.e-8)
        assert_allclose(profile(r), original(r), rtol=1.e-7)
        with patch(name, return_value=failed) as solve:
            with self.assertRaisesRegex(ValueError, "Could not match zero outer Bernoulli"):
                cooling_flow(*args, gravity=model)
            self.assertEqual(solve.call_count, 2)

    def test_invalid_inputs(self):
        for kw in [dict(stellar_fraction=-.1), dict(concentration=0.), dict(half_mass_ratio=.9)]:
            with self.assertRaises(ValueError):
                NFWStars(H, **kw)
        with self.assertRaisesRegex(ValueError, 'at rout'):
            cooling_flow(INNER, R, V*1.1, RS, hydrogen(), gravity=NFWStars(H))
        with self.assertRaisesRegex(ValueError, 'spherical geometry'):
            cooling_flow(INNER, R, V, RS, hydrogen(), gravity=NFWStars(H), geometry=True)


if __name__ == "__main__":
    unittest.main()
