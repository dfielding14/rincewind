"""Find shocks whose gas cools at once, and record every parcel they pass."""
import unittest
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np

from rincewind.mesh import precursor_scale
from rincewind.parcels import tracker
from rincewind.physics import Cooling
from rincewind.radial import centers, volumes
from rincewind.shock import Shock, find_shock


class ForwardShock(unittest.TestCase):
    def test_adiabatic_turbulent_pressure_jump_and_thermal_cooling(self):
        # A Mach 3 shock with half the upstream pressure in eddies.
        x = np.linspace(1., 2., 25)
        q = np.tile([1., 0., .3, 0.], (24, 1))
        p = np.full(24, .6)
        p[:12] *= 11.
        heat = 6.6-.3*3.**(5./3.)
        q[:12] = [3., 2., heat, 0.]
        shock = find_shock(x, q, 1., Cooling.power_law(1., 0., .01), pressure_total=p)
        np.testing.assert_allclose([shock.radius, shock.mach, shock.T_pre, shock.T_post, shock.J],
                                   [1.5, 3., .3, heat/3., heat/(.3*9.)])

    def test_precursor_crosses_a_change_in_cell_width(self):
        # A Mach 3 jump at face 10 followed by a linear precursor. At face 20
        # the mesh coarsens by 100 and the velocity difference peaks again.
        x = 2.+np.r_[np.arange(21)*1.e-4, .002+np.arange(1, 11)*.01]
        r = centers(x)
        q = np.tile([1., -2., .4, 0.], (30, 1))
        slope = (r[20]-r[10:20])/(r[20]-r[19])
        q[10:20, :3] += slope[:, None]*[1/3, .25, .25]
        rho, v, p = q[10, :3]
        q[:10] = [3*rho, v+2*np.sqrt(5*p/(3*rho)), 11*p, 0.]

        def detect():
            shock = find_shock(x, q, 1., None)
            front, _, _, found = precursor_scale(x, q, q[:, 0] > 1.1, 0, .001, xp=np)
            self.assertTrue(found)
            self.assertEqual(x[front], shock.radius)
            return shock

        shock = detect()
        np.testing.assert_allclose([shock.radius, shock.T_post], [x[10], 11*p/(3*rho)])

        # Separate the outer jump with uniform gas. It is now a genuine weak
        # shock of Mach sqrt(1.5). Keep it even when it stalls.
        q[16:20] = q[19]
        q[:, 1] += 1.
        shock = detect()
        np.testing.assert_allclose([shock.radius, shock.speed, shock.mach],
                                   [x[20], 0., np.sqrt(1.5)], atol=1.e-12)

    def test_gas_that_cools_at_once(self):
        # Mach 3 in gas falling inward at 0.5, with upstream sound speed 1. The gas drops straight to the cutoff.
        x = np.linspace(2.99, 3.01, 2001)
        q = np.tile([1., -.5, .6, 0.], (2000, 1))
        rho = (9.6+np.sqrt(9.6**2-4*.01*9))/.02  # Conserve mass and momentum at T = 0.01.
        q[:1000] = [rho, 2.5-3/rho, .01*rho, 0.]
        q[999] = [100., 2., 2., 0.]  # The front smears one cell.
        q[1000:, 2] *= 1-.8*np.exp((3-centers(x)[1000:])/5.e-4)  # Conduction cools the inflow just ahead.
        shock = find_shock(x, q, 1., Cooling.power_law(1., 0., .01))
        np.testing.assert_allclose([shock.radius, shock.speed, shock.mach, shock.T_pre], [3., 2.5, 3., .6], rtol=.02)

    def test_inflow_that_keeps_warming(self):
        # Ahead of an adiabatic Mach 3 shock T rises as r^40, first without end and then up to
        # gas in which the front would be subsonic. Report the gas next to the jump.
        x = np.linspace(2., 4., 2001)
        for top in (np.inf, 100.):
            q = np.tile([1., -.5, .6, 0.], (2000, 1))
            q[:, 2] *= np.minimum((centers(x)/3)**40, top)
            q[:1000] = [3., 1.5, 6.6, 0.]
            q[0, 2] = .01  # Cold gas at the inner edge is not the inflow.
            shock = find_shock(x, q, 1., Cooling.power_law(1., 0., .01))
            np.testing.assert_allclose([shock.mach, shock.T_pre, shock.J], [3., .6, 11/9], rtol=.05)

    def test_front_crosses_a_face_of_a_moving_mesh(self):
        # The front advances one cell while the mesh moves by 0.3 cells. The parcel at 1.105 lies in between.
        x = np.linspace(1., 2., 101)
        moved = np.r_[x[0], x[1:-1]+.003, x[-1]]
        gas = jnp.array([1., 0., 1.5, 0.])
        label = 4*np.pi/3*(1.105**3-1)
        front = Shock(*np.full(9, np.nan))._replace(speed=.1)
        with patch("rincewind.parcels.find_shock") as find:
            find.return_value = front._replace(radius=x[10])
            track, observe = tracker([label-1.e-6, label+1.e-6], Mock(x=x, U=jnp.outer(volumes(x), gas)), .5, (0., 3.), None)
            find.return_value = front._replace(radius=moved[11])
            track = observe(track, .01, .01, moved, jnp.outer(volumes(moved), gas), 0., np.zeros((100, 3)))
        self.assertEqual(track["t_shock"][0], .01)
