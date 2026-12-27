"""Planar pressure waves with no wake decay or return to isotropy."""

from dataclasses import replace
from functools import partial
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind.cascade import Cascade
from rincewind import flux_memory, radhydro as rh
from rincewind.radhydro import gas, multifluid


def tube(n, return_time=np.inf):
    """Unit area [cm²] and length [cm], reflecting left and open right."""
    x = np.linspace(0., 1., n+1)
    z = np.zeros(n)
    g = gas.Grid(x, .5*(x[1:]+x[:-1]), np.ones(n+1), np.diff(x), z, x*0., z, z)
    model = rh.Medium(turbulence=Cascade(decay=0., separate_wakes=True),
                      stress=rh.WakeStress(axial_fraction=.8, return_time=return_time))
    w = rh.Wind(x, .5, rh.hydrogen(), mode="cie", annuli=4, medium=model)
    w.inputs = w.inputs._replace(grid=g)
    return w, w.initial(1., 1000., ions=[1., 0.])


def seed(w, s, rho, v, heat, axial, transverse):
    """Use specific energies [erg/g]. Transverse includes both directions."""
    m = rho*w.inputs.grid.volume
    k = axial+transverse
    U = np.column_stack((m, m*v, m*(heat+k+.5*v*v), m*0.))
    KL = np.column_stack((m*0., m*0., m*k, m*k*.01))
    f = np.broadcast_to(axial/np.where(k > 0., k, 1.), m.shape)
    return s._replace(U=U, ions=np.column_stack((m, m*0.)),
                      medium=s.medium._replace(KL=KL, axial=f))


def fields(g, s):
    """Independent pressure and sound speed from the frozen planar strain law."""
    m, q, E, _ = s.U.T
    wake = s.medium.KL[:, 2]/m
    axial = wake*s.medium.axial
    rho, v = m/g.volume, q/m
    heat = E/m-.5*v*v-wake
    pressure = rho*(2./3.*heat+2.*axial)
    sound = (10./9.*heat+6.*axial)**.5
    return rho, v, heat, pressure, sound


@partial(jax.jit, static_argnames=("opt",))
def propagate(p, opt, start, end, cfl=.49):
    """Hydro alone. Check realizability every step without retries."""
    g = p.grid
    _, _, _, P, c = fields(g, start)

    def step(s):
        _, v, _, _, sound = fields(g, s)
        dt = jnp.minimum(end-s.time, cfl*jnp.min(g.volume/(abs(v)+sound)))
        _, ok, U, ions, src, out, _, extra, *_ = multifluid.hydro(p, opt, s, dt, 0., 0., None)
        return s._replace(U=U, ions=ions, medium=extra, time=s.time+dt,
                          source=s.source+src, out=s.out+out, steps=s.steps+1,
                          rejected=s.rejected+jnp.logical_not(ok))

    def advance(s, _):
        s = jax.lax.cond(s.time < end, step, lambda t: t, s)
        rho, v, heat, pressure, _ = fields(g, s)
        f = s.medium.axial
        norm = jnp.mean(((pressure-P[-1])/c[-1]**2)**2 + (v/c[-1])**2)**.5
        return s, jnp.array([rho.min(), heat.min(), s.medium.KL.min(), f.min(), f.max(), norm])

    return jax.lax.scan(advance, start, None, length=2*len(start.U))


class WakeWaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wind, cls.blank = tube(128)

    def evolve(self, start, end):
        w = self.wind
        s, history = jax.device_get(propagate(w.inputs, w.options, start, end))
        self.assertEqual(s.time, end)
        self.assertEqual(s.rejected, 0)
        self.assertTrue(np.isfinite(history).all())
        self.assertGreater(history[:, :2].min(), 0.)
        self.assertGreaterEqual(history[:, 2:4].min(), 0.)
        self.assertLessEqual(history[:, 4].max(), 1.)
        assert_allclose(s.U.sum(0)+s.out[:4], start.U.sum(0), atol=2.e-13, rtol=2.e-13)
        return s, history

    def test_frozen_wake_sound_and_compression(self):
        w = self.wind
        x = w.inputs.grid.center
        # k_x varies as rho² and k_perp is constant under planar compression.
        def pulse(x):
            return 1.e-5*np.exp(-.5*((x-.30)/.05)**2)
        rho = 1.+pulse(x)
        c = np.sqrt(10./9.*.1 + 6.*.72)
        start = seed(w, self.blank, rho, c*pulse(x), .1*rho**(2./3.), .72*rho**2, .18)
        s, _ = self.evolve(start, .24/c)
        d, v, _, _, _ = fields(w.inputs.grid, s)
        exact = pulse(x-.24)
        self.assertLess(abs(d-1.-exact).sum()/exact.sum(), .06)
        self.assertLess(abs(v/c-exact).sum()/exact.sum(), .06)
        k = s.medium.KL[:, 2]/s.U[:, 0]
        assert_allclose(k*s.medium.axial, .72*d**2, atol=1.e-8, rtol=0.)
        assert_allclose(k*(1.-s.medium.axial), .18, atol=1.e-8, rtol=0.)

    def test_grid_wave_damps_with_large_axial_stress(self):
        w = self.wind
        x = w.inputs.grid.center
        d = 1.e-5*(-1.)**np.arange(len(x))*np.exp(-.5*((x-.5)/.05)**2)
        c = np.sqrt(10./9.*.001+6.*.999)
        start = seed(w, self.blank, 1.+d, c*d, .001*(1.+d)**(2./3.), .999*(1.+d)**2, 0.)
        _, tr = self.evolve(start, 16./(len(x)*c))
        norm = np.sqrt(2.*np.mean(d*d))
        self.assertLess(tr[:, -1].max(), norm)
        self.assertLess(tr[-1, -1], .01*norm)

    def test_moving_pressure_contact_with_a_jump_in_wake_energy(self):
        w = self.wind
        x = w.inputs.grid.center
        d = np.where(x < .5, 1., 2.)
        share = np.where(x < .5, .9, 0.)
        start = seed(w, self.blank, d, .6, 1.5*(1.-share)/d, .5*share/d, .25/d)
        state, _ = self.evolve(start, .05)
        _, v, _, p, _ = fields(w.inputs.grid, state)
        # Exclude the waves launched at the reflecting left boundary.
        middle = abs(x-.5) < .17
        assert_allclose(v[middle], .6, rtol=1.e-10)
        assert_allclose(p[middle], 1., rtol=1.e-10)

    def test_transverse_energy_is_passive_in_a_planar_blast(self):
        w = self.wind
        e = np.where(w.inputs.grid.center < .5, 1., .001)
        end = .2/np.sqrt(10./9.*.001)
        # Compare at fixed thermal pressure with and without a large K_perp.
        quiet = seed(w, self.blank, 1., 0., .001*e, 0., 0.)
        wake = seed(w, self.blank, 1., 0., .001*e, 0., .999*e)
        a, _ = self.evolve(quiet, end)
        b, _ = self.evolve(wake, end)
        assert_allclose(b.U[:, :2], a.U[:, :2], atol=1.e-10, rtol=1.e-7)
        assert_allclose(b.U[:, 2]-b.medium.KL[:, 2], a.U[:, 2], atol=1.e-12, rtol=1.e-7)

    def test_flux_memory_fast_mode_and_grid_wave(self):
        w, blank = self.wind, self.blank
        model = w.options.medium
        cascade = replace(model.turbulence, flux_memory=True, mixing=1./3.)
        opt = replace(w.options, medium=replace(model, turbulence=cascade))
        grid = w.inputs.grid
        x = grid.center
        # Background energies per gram in heat, stellar eddies and wake.
        g, e, star, wake, f = 2./3., .08, .60, .32, .7
        k, a = star+wake, f*wake
        beta, sigma2 = (g*star+2.*a)/k, g*k
        c2 = (1.+g)*g*(e+star)+6.*a
        D = g*g*e+beta**2*k
        # At zero background flux the frozen outer speeds are ±sqrt(z).
        z = .5*(c2+sigma2+np.sqrt((c2-sigma2)**2+4.*D*sigma2))
        c = np.sqrt(z)
        self.assertGreater(c, 1.05*np.sqrt(c2))
        self.assertLess(c, flux_memory.SIGNAL*np.sqrt(c2))
        pulse = 1.e-5*np.exp(-.5*((x-.4)/.06)**2)
        for short in (False, True):
            d = pulse*(-1.)**np.arange(len(x)) if short else pulse
            # Right-moving eigenvector of the undamped pressure equations.
            de = g*e*z/(z-sigma2)*d
            dk = beta*k*z/(z-sigma2)*d
            ks = (k+dk)*star/k*(1.+(g-beta)*d)
            ka = (k+dk)*a/k*(1.+(2.-beta)*d)
            start = seed(w, blank, 1.+d, c*d, e+de+ks, ka, k+dk-ks-ka)
            KL = start.medium.KL.copy()
            KL[:, 0] = start.U[:, 0]*ks
            KL[:, 1::2] = 1.e6*KL[:, ::2]  # long response time
            J = np.zeros_like(KL)
            J[:, :2] = (grid.volume*sigma2/c)[:, None]*np.column_stack((de, dk))
            start = start._replace(medium=start.medium._replace(KL=KL, J=J))
            end = .2/c
            s, tr = jax.device_get(propagate(w.inputs, opt, start, end, .49/flux_memory.SIGNAL))
            self.assertEqual(s.time, end)
            self.assertEqual(s.rejected, 0)
            assert_allclose(s.U.sum(0)+s.out[:4], start.U.sum(0), atol=2.e-13, rtol=2.e-13)
            if short:
                norm = np.sqrt(np.mean(d*d)*((z/c2)**2+z/c2))
                self.assertLess(tr[:, -1].max(), norm)
                self.assertLess(tr[-1, -1], .02*norm)
            else:
                pressure = fields(grid, s)[3] - g*(e+star)-2.*a
                fourier = np.exp(-2j*np.pi*x)
                amplitude = (pressure@fourier)/(z*(d@fourier))
                assert_allclose(-np.angle(amplitude)/(2.*np.pi*end), c, rtol=.008)
                assert_allclose(abs(amplitude), 1., atol=.02)

    def test_blast_with_wake_dominated_internal_energy(self):
        w = self.wind
        e = np.where(w.inputs.grid.center < .5, 1., .001)
        start = seed(w, self.blank, 1., 0., .05*e, .76*e, .19*e)
        _, _, _, P, c = fields(w.inputs.grid, start)
        end = .2/c[0]
        s, _ = self.evolve(start, end)
        # Before the waves reach either boundary only the pressure impulse enters.
        assert_allclose(s.U[:, 1].sum(), end*(P[0]-P[-1]), rtol=1.e-8)
        self.assertGreater(fields(w.inputs.grid, s)[0].max(), 2.5)


if __name__ == "__main__":
    unittest.main()
