"""Area-dependent wall forces, nozzle flow and moving-volume conservation."""

from functools import partial
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq

from rincewind.geometry import Flared, Fluted, Tabulated
from rincewind.physics import GAMMA
from rincewind.radhydro import gas, material


def integrals(g, rho=1., speed=0., pressure=1.):
    mass = rho*np.asarray(g.volume)
    energy = pressure/(GAMMA-1)*g.volume + mass*(.5*speed**2+g.phi)
    return np.column_stack((mass, mass*speed, energy, .3*mass))


class TubeGas(unittest.TestCase):
    def test_cone_and_spherical_default(self):
        x = np.linspace(.1, 2., 12)
        sphere = gas.grid(x, 1.)
        cone = gas.grid(x, 1., geometry=Fluted(1., 1., 1., 1., omega=np.pi))
        self.assertIsNone(sphere.moment)
        assert_allclose(cone.center, sphere.center)
        assert_allclose(4*cone.volume, sphere.volume)
        assert_array_equal(cone.source, sphere.source)
        fluxes = jax.jit(gas.fluxes)
        a = fluxes(sphere, integrals(sphere, pressure=1.+sphere.center))
        b = fluxes(cone, integrals(cone, pressure=1.+cone.center))
        for full, quarter in zip(a, b):
            assert_allclose(full, 4*quarter, atol=5.e-14)
        with self.assertRaisesRegex(ValueError, "radius"):
            gas.grid(x, 1., geometry=Flared(.9, 2.))

    def test_pressure_in_a_contraction(self):
        tube = Fluted(1., .2, 1.5, .08)
        x = np.linspace(0., 2.4, 32)
        g = gas.grid(x, tube.R, geometry=tube)
        self.assertTrue(np.any(np.diff(g.area) < 0.))
        flux, force = jax.jit(gas.fluxes)(g, integrals(g, pressure=1.+.3*g.center))
        # Away from first-order boundaries the net force is exactly -V dP/dr.
        assert_allclose((force-np.diff(flux[:, 1]))[2:-2], -.3*g.volume[2:-2], rtol=1.e-12)

        g = gas.grid(x, tube.R, np.log1p, geometry=tube)
        rho = np.exp(-g.phi)
        flux, force = jax.jit(gas.fluxes)(g, integrals(g, rho, pressure=rho))
        assert_allclose(force, np.diff(flux[:, 1]), atol=2.e-14)
        assert_allclose(flux[:, 0], 0., atol=2.e-14)

    def test_supersonic_nozzle_convergence(self):
        tube = Fluted(1.95, .2, 2., .075)
        sonic_area = .8*tube.area(2.05)

        def ratio(mach):
            b = (2+(GAMMA-1)*mach**2)/(GAMMA+1)
            return b**((GAMMA+1)/(2*(GAMMA-1)))/mach

        def error(n):
            x = np.r_[1.93, np.linspace(tube.R, 2.05, n+1)]
            g = gas.grid(x, tube.R, geometry=tube)
            # Isentropic solution with unit sonic density and sound speed.
            mach = np.array([brentq(lambda m: ratio(m)-a, 1., 5.)
                             for a in tube.area(g.center)/sonic_area])
            c2 = (GAMMA+1)/(2+(GAMMA-1)*mach**2)
            rho = c2**(1/(GAMMA-1))
            u = integrals(g, rho, mach*np.sqrt(c2), rho*c2/GAMMA)
            flux, _ = jax.jit(gas.fluxes)(g, u)
            exact = sonic_area*np.array([1., .5+1/(GAMMA-1)])
            interior = np.asarray(flux)[(x >= 1.97) & (x <= 2.03)]
            return np.mean(abs(interior[:, [0, 2]]/exact-1), axis=0)

        coarse, fine = error(24), error(48)
        self.assertTrue(np.all(fine < .32*coarse))
        self.assertTrue(np.all(fine < 2.e-4))

    def test_moving_faces_sweep_the_cell_volume(self):
        tube = Tabulated(1., (1., 1.2, 1.4, 1.5, 2.4), (1., 1.5, .9, 1., 2.))
        g0 = gas.grid(np.linspace(0., 2.4, 25), tube.R, geometry=tube)
        mesh = material.setup(g0, 12, tube.R, [], None, None, cells=3)
        stage = jax.jit(partial(material.stage, geometry=tube))
        dt = .01
        for speed in (-.5, .5):
            g = g0
            for original in (None, g0):
                h, flux, _, ok = stage(mesh, g, integrals(g, speed=speed), dt, original)
                self.assertTrue(ok)
                assert_array_equal(flux[12:16, 0], 0.)
                assert_allclose(flux[12:16, 2], speed*g.area[12:16], rtol=1.e-13)
                # At unit density the mass flux deficit gives the swept volume.
                sweep = dt*(g.area*speed-flux[:, 0])
                change = h.volume-g.volume
                if original is not None:
                    change += h.volume-original.volume
                assert_allclose(np.diff(sweep), change, rtol=1.e-12, atol=1.e-15)
                g = h

    def test_small_signed_displacements_in_cgs(self):
        R = 1.e21
        tube = Flared(R, 3*R)
        r = R*np.array([1., 1., 2., 2.])
        target = r+np.array([-1., 1., -1., 1.])*1.e-12*R
        volume = (target-r)*tube.mean_area(r, target)
        invert = jax.jit(partial(material._tube_radius, tube, (0., 3*R)))
        radius, ok = invert(r, volume)
        self.assertTrue(ok)
        self.assertTrue(np.all(abs(radius-target) <= np.spacing(target)))
        _, ok = invert(r, np.full_like(r, 1000*R**3))
        self.assertFalse(ok)
