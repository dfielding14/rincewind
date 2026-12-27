"""Repeated scattering against an independent discrete transfer solve."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro.scattered import redistribute
from rincewind.radhydro import gas, rays


@partial(jax.jit, static_argnames=("transient", "limit"))
def sphere(grid, chords, opacity, scatter, birth, background, transient, limit=128):
    volume = grid.volume[:, None]
    area = scatter*volume
    dt = grid.edge[-1]/(4.*rays.C)
    old = rays.isotropic(chords, background) if transient else None
    empty = jax.tree.map(jnp.zeros_like, old)

    def light(source, sky, initial):
        beam = rays.transport(chords, opacity+scatter, source, sky, initial, dt)
        return beam.path/volume, beam.radial/volume, beam

    primary = light(birth, background, old)

    def emit(source):
        return light(source, background*0., empty)

    (flux, radial, beam), error, steps = redistribute(area, primary, emit, tol=1.e-11, limit=limit)
    supply = jnp.pi*grid.area[-1]*background + birth.sum(0)
    lost = (opacity*volume*flux).sum(0) + beam.escaped
    if transient:
        lost += (rays.inventory(beam.stored)-rays.inventory(old))/dt

    # Each column measures the fractions scattered after emitting one
    # photon in one shell. Invert the matrix separately in each group.
    eye = jnp.eye(len(volume))
    def column(src):
        return area*emit(jnp.broadcast_to(src[:, None], birth.shape))[0]
    kernel = jax.vmap(column)(eye).transpose(2, 1, 0)
    source = jnp.linalg.solve(eye-kernel, (area*primary[0]).T[..., None])[..., 0].T
    secondary = emit(source)
    return (flux, radial), (primary[0]+secondary[0], primary[1]+secondary[1]), lost, supply, error, steps


class Scattering(unittest.TestCase):
    def test_no_light_or_no_escape(self):
        s = jnp.ones((2, 1))
        z = jnp.zeros_like(s)
        def trap(source):
            return source, z
        # Stale light from a previous step is only a guess.
        dark, error, n = redistribute(s, (z, z), trap, guess=s)
        assert_allclose(dark, 0.)
        self.assertEqual(error, 0.)
        self.assertEqual(n, 0)
        # No steady solution with a source in a perfect trap.
        _, error, _ = redistribute(s, (s, z), trap)
        self.assertTrue(np.isinf(error))

    def test_dense_reference_and_photon_conservation(self):
        e = np.linspace(0., 1.e19, 9)
        grid = gas.grid(e, e[2])
        k = np.ones((8, 3))/e[-1]
        # One transparent group and one conservative scattering group.
        a, s = k*[0., 1., 0.], k*[0., 3., 5.]
        source = grid.source[:, None]*np.full(3, 1.e43)
        sky = np.full(3, 3.)
        for transient in (False, True):
            for limit in (1, 128):
                light, exact, lost, supply, error, steps = sphere(
                    grid, rays.chords(e, e), a, s, source, sky, transient, limit)
                assert_allclose(lost, supply, rtol=2.e-14)
                self.assertTrue((light[0] >= 0.).all())
                if limit == 1:
                    self.assertGreater(error, 1.e-4)
                else:
                    self.assertLess(error, 1.e-11)
                    self.assertLess(steps, limit)
                    assert_allclose(light, exact, rtol=1.e-9, atol=1.e-10*np.max(exact))

    def test_isotropic_field_in_scattering_sphere(self):
        e = np.linspace(0., 1.e19, 9)
        grid = gas.grid(e, e[2])
        blank = np.zeros((8, 3))
        sky = np.full(3, 1.)
        for transient in (False, True):
            (flux, radial), _, lost, supply, error, _ = sphere(
                grid, rays.chords(e, e), blank, blank+1.e-19, blank, sky, transient)
            self.assertLess(error, 1.e-11)
            assert_allclose(lost, supply, rtol=2.e-14)
            assert_allclose(flux, 4*np.pi, rtol=1.e-10)
            assert_allclose(radial, 0., atol=1.e-10)

    def test_uniform_flow_with_sign_of_work(self):
        # Pure scattering, unit transport depth and uniform emission
        # within R/4. The two groups pay equal and opposite signed work
        # to first order in v/c. A third group counts all photons.
        e = np.linspace(0., 1.e19, 65)
        g, path = gas.grid(e, e[16]), rays.chords(e, e)
        opacity = jnp.full((64, 3), 1./e[-1])
        beta = jnp.array([.003, -.003, 0.])

        def sweep(q):
            ray = rays.transport(path, opacity, q, jnp.zeros(3))
            return ray.path, ray.radial, ray.escaped

        first = sweep(jnp.broadcast_to(g.source[:, None], opacity.shape))
        (_, radial, escaped), error, _ = redistribute(
            opacity, first, sweep, velocity=lambda h: beta, tol=1.e-9)
        self.assertLess(error, 1.e-9)
        force = (radial*opacity).sum(0)   # L/c units
        assert_allclose(escaped+beta*force, 1., atol=2.e-14, rtol=0.)
        assert_allclose(force[-1], 1.-3./16., rtol=.002)
        # dL/dr = stellar emission per radius - beta*opacity*L.
        mu, weight = np.polynomial.legendre.leggauss(16)
        x = .5*(1.+mu)
        exact = (1.5*weight*x*x) @ np.expm1((.25*x[:, None]-1.)*beta)
        assert_allclose(escaped[:2]-1., exact[:2], rtol=.002)

    def test_moving_pulse(self):
        # Carry photon counts and energy/nominal photon as parallel groups.
        # The first group is purely scattering. The second also absorbs.
        e = np.linspace(0., 1.e19, 9)
        grid, path = gas.grid(e, e[2]), rays.chords(e, e)
        vol = grid.volume[:, None]
        dt = e[-1]/(2.*rays.C)
        a = jnp.broadcast_to(jnp.array([0., 1., 0., 1.])/e[-1], (8, 4))
        s = jnp.full_like(a, 2./e[-1])
        photon = jnp.array([1.e-11, 2.e-11])
        mass = jnp.full(8, 1.e30)
        dark = jnp.zeros(4)
        empty = rays.isotropic(path, dark)

        @jax.jit
        def step(stored, speed, stars):
            def light(source, initial):
                ray = rays.transport(path, a+s, source, dark, initial, dt)
                return ray.path/vol, ray.radial/vol, ray

            def kick(radial):
                return (dt*((a+s)*vol*radial)[:, 2:]) @ (photon/rays.C)

            def velocity(radial):
                v = speed+.5*kick(radial)/mass
                return v[:, None]/rays.C*jnp.array([0., 0., 1., 1.])

            first = light(grid.source[:, None]*stars, stored)
            (flux, radial, ray), err, _ = redistribute(
                s*vol, first, lambda q: light(q, empty), velocity=velocity)
            beta = velocity(radial)
            work = dt*s*vol*radial*beta
            absorbed = dt*a*vol*flux
            total = rays.inventory(ray.stored)+dt*ray.escaped+(absorbed+work).sum(0)
            heat = ((absorbed-dt*a*vol*radial*beta)[:, 2:]) @ photon
            received = (absorbed+work)[:, 2:] @ photon
            return ray.stored, speed+kick(radial)/mass, err, total, received, heat

        previous, v = empty, np.full(8, 6.e7)
        for luminosity in (1.e51, 0., 0.):
            following, u, err, total, received, heat = step(previous, v, luminosity)
            self.assertLess(err, 1.e-7)
            assert_allclose(total, rays.inventory(previous)+dt*luminosity, rtol=2.e-14)
            assert_allclose(.5*mass*(u-v)*(u+v)+heat, received, rtol=1.e-8, atol=1.e-14*max(received))
            previous, v = following, u
        number, energy = np.split(np.asarray(rays.inventory(previous)), 2)
        self.assertLess(energy[0], number[0])

    def test_opaque_inflow(self):
        # Almost none of the first scattered light escapes. An unbounded
        # correction for work on the inflow can give a negative trial source.
        e = np.linspace(0., 1., 17)
        g, path = gas.grid(e, e[4]), rays.chords(e, e)
        k = jnp.full((16, 3), 10.)
        beta = jnp.array([.003, -.003, 0.])
        def emit(q):
            ray = rays.transport(path, k, q, jnp.zeros(3))
            return ray.path, ray.radial, ray.escaped
        primary = emit(jnp.broadcast_to(g.source[:, None], k.shape))
        (field, radial, out), error, n = redistribute(
            k, primary, emit, velocity=lambda _: beta, tol=1.e-9)
        self.assertLess(error, 1.e-9)
        self.assertLess(n, 128)
        self.assertTrue((field >= 0.).all())
        self.assertLess(out[0], 1.)
        self.assertGreater(out[1], 1.)
        assert_allclose(out + (beta*k*radial).sum(0), 1., atol=1.e-13, rtol=0.)
