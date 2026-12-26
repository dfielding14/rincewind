"""Launch masses, independent velocities and exchange with one shared hot gas."""

from dataclasses import replace
import io
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, Exchange, Sizes, rates
from rincewind.cold_flow import velocity
from rincewind.multiphase import CP, exchange, population, source
from rincewind.physics import GAMMA, Cooling
from rincewind.radial import primitives, volumes
from rincewind.wind import simulate


class Launch(unittest.TestCase):
    def test_power_law_preserves_mass_and_count(self):
        for n in (1, 4, 16):
            sizes = Sizes.power_law(1., 1000., n)
            np.testing.assert_allclose(sizes.weights, 1/n)
            self.assertAlmostEqual(sizes.mean, np.log(1000.)/(1.-.001))
            flat = Sizes.power_law(1., 1000., n, slope=-1.)
            self.assertAlmostEqual(flat.mean, 999./np.log(1000.))

    def test_invalid_launch(self):
        for masses, fractions in (([], []), ([0.], [1.]), ([1., 2.], [1.]),
                                  ([1.], [.5]), ([1.], [np.nan])):
            with self.assertRaises(ValueError):
                Sizes(masses, fractions)
        with self.assertRaisesRegex(ValueError, "fixed"):
            Clouds(0., 0., Sizes([1.], [1.]), .1, population="breakup_coagulation")

    def test_invalid_annuli(self):
        for annuli in ([1., 1.2], [[1., 1.]], [[0., 1.2]], [[1.3, 1.2]], [[1., np.inf]]):
            with self.assertRaises(ValueError):
                Sizes([1.], [1.], annuli)
        with self.assertRaisesRegex(ValueError, "within"):
            Clouds(.1, .3, Sizes([1.], [1.], [[1., 1.5]]), .1)
        narrow = Sizes([1.], [1.], [[1.256, np.nextafter(1.256, np.inf)]])
        with self.assertRaisesRegex(ValueError, "zero width"):
            simulate(rsrc=.4, clouds=Clouds(.1, .3, narrow, .1))

    def test_launch_radius_classes_preserve_local_source(self):
        edges = np.array([1., 1.1, 1.2, 4/3])
        V = volumes(edges)
        sizes = Sizes([.01]*3, V/V.sum(), np.column_stack((edges[:-1], edges[1:])))
        model = Clouds(.1, .3, sizes, .1)
        gravity = (.4, 10.)
        inject = jax.jit(lambda x: source(x, gravity, 2., model))
        # Move a face from a tiny overlap to the other side of a class boundary.
        for face in (np.nextafter(1.1, 1.), 1.15):
            x = 2.*jnp.array([.9, face, 1.3, 1.5])
            s = inject(x)
            full = source(x, gravity, 2., replace(model, mass=.01))
            np.testing.assert_allclose(s.sum(0), full, rtol=1.e-14)
            np.testing.assert_allclose(s[:, :, 4].sum(1), model.mdot*(V/V.sum())/.01)
            self.assertEqual(s[0, 1, 0] > 0., face < 1.1)
            np.testing.assert_array_equal(s[0, 2], 0.)
            np.testing.assert_array_equal(s[2, 0], 0.)
        for row, c in zip(s, model.classes()):
            np.testing.assert_allclose(row, source(x, gravity, 2., c))
        rev = Sizes(sizes.masses[::-1], sizes.weights[::-1], sizes.annuli[::-1])
        np.testing.assert_allclose(source(x, gravity, 2., replace(model, mass=rev)), s[::-1])
        np.testing.assert_array_equal(source(x, gravity, 2., replace(model, mdot=0.)), 0.)

        archive = io.BytesIO()
        np.savez(archive, **{"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()})
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as run:
            self.assertEqual(Clouds.from_run(run), model)

    def test_moving_wind_and_archive(self):
        sizes = Sizes([1.e-8, 1.e-6], [.6, .4])
        model = Clouds(.002, .3, sizes, .0025)
        run = simulate(rho0=.01, n=32, end=.006, frames=2, clouds=model)
        self.assertEqual(Clouds.from_run(run), model)
        C = run["cold_classes"]
        np.testing.assert_array_equal(C.sum(1), run["cold_U"])
        injected = run["cold_injected"]
        np.testing.assert_allclose(injected[:, 0], model.mdot*run["t"])
        np.testing.assert_allclose(injected[:, 4], injected[:, 0]/sizes.mean)
        for key in ("residual", "cold_residual", "hot_residual"):
            np.testing.assert_allclose(run[key], 0., atol=1.e-11)

        # Summed cold energy includes the variance of class speeds in each shell.
        c = run["cold_U"][-1]
        dispersion = .5*(C[-1, ..., 0]*(velocity(C[-1])-velocity(c))**2).sum(0)
        self.assertGreater(float(dispersion.sum()), 0.)
        np.testing.assert_allclose(c[:, 2], c[:, 0]*(CP*model.temperature+.5*velocity(c)**2)+dispersion)
        with self.assertRaisesRegex(ValueError, "cold_classes"):
            rates(run["q"][-1], c, model, None)


class SharedGas(unittest.TestCase):
    x = jnp.array([1., 1.1])
    gravity = (0., 10.)
    model = Clouds(0., 0., Sizes([.01, .1], [.7, .3]), .1)
    cooling = Cooling.power_law(.2, 0., .1)

    def pair(self, model, v=.2, T=1.):
        V = volumes(self.x)
        U = V[:, None]*jnp.array([1., .5, .125+T/(GAMMA-1), .8])
        C = population(.3*V, v, self.x, self.gravity, model)
        return U, C

    def step(self, U, C, dt, model):
        return exchange(U, C, self.x, dt, self.gravity, model, self.cooling)

    def test_same_area_can_reverse_growth(self):
        # Choose the control radius to give xi=1.25 in the common hot gas.
        tcool = self.model.temperature/((GAMMA-1)*.2)
        radius = 1.25*self.model.f_turb*.3*tcool
        mass = 4*np.pi/3 * radius**3 / self.model.temperature
        two = Sizes([mass*.55**3, mass*5.5**3], [.5, .5])
        reaction = []
        for launch in (mass, two):
            model = replace(self.model, mass=launch)
            u, c = self.pair(model)
            q = primitives(u, self.x, self.gravity)
            r = rates(q, c, model, self.cooling)
            reaction.append([v.sum() for v in r[:3]])
        grow, loss, drag = np.array(reaction).T
        self.assertAlmostEqual(loss[0], loss[1])
        self.assertAlmostEqual(drag[0], drag[1])
        np.testing.assert_allclose(grow/loss, [1.0574, .9010], atol=5.e-5)

    def test_identical_classes_recover_one_size(self):
        model = replace(self.model, mass=Sizes([.01, .01], [.7, .3]))
        one = replace(model, mass=.01)
        h, c, t, f = self.step(*self.pair(model), .01, model)
        hs, cs, ts, fs = self.step(*self.pair(one), .01, one)
        np.testing.assert_allclose(h, hs)
        np.testing.assert_allclose(c.sum(0), cs)
        self.assertAlmostEqual(float(t.mix_radiated), float(ts.mix_radiated))
        self.assertAlmostEqual(float(f), float(fs))

    def test_opposite_slips_and_order_independence(self):
        u, c = self.pair(self.model, jnp.array([[-.1], [1.]]))
        sizes = self.model.mass
        reverse = replace(self.model, mass=Sizes(sizes.masses[::-1], sizes.weights[::-1]))
        h, a, t, _ = self.step(u, c, .004, self.model)
        h2, a2, _, _ = self.step(u, c[::-1], .004, reverse)
        np.testing.assert_allclose(h2, h)
        np.testing.assert_allclose(a2[::-1], a)
        self.assertGreater(float(velocity(a)[0, 0]), -.1)
        self.assertLess(float(velocity(a)[1, 0]), 1.)
        np.testing.assert_allclose(h-u+(a-c).sum(0)[:, :4], [[0., 0., -t.mix_radiated, 0.]], atol=2.e-15)
        np.testing.assert_allclose(a[..., 2], a[..., 0]*(CP*self.model.temperature+.5*velocity(a)**2))

    def test_smooth_exchange_is_second_order(self):
        step = jax.jit(lambda u, c, dt: self.step(u, c, dt, self.model))
        results = []
        for n in (4, 8, 16):
            u, c = self.pair(self.model)
            for _ in range(n):
                u, c, _, _ = step(u, c, .06/n)
            results.append(np.asarray(c))
        ratio = np.linalg.norm(results[0]-results[1])/np.linalg.norm(results[1]-results[2])
        self.assertAlmostEqual(ratio, 4., delta=.2)

    def test_share_donor_at_temperature_limit(self):
        # Each class requests condensation in proportion to its launch mass.
        model = replace(self.model, law=lambda s, m, table: Exchange(grow=m.mass))
        u, c = self.pair(model, T=1.0002*model.temperature)
        h, a, t, _ = self.step(u, c, .01, model)
        gain = np.asarray(a-c)[:, 0, 0]
        self.assertAlmostEqual(gain[1]/gain[0], 10.)
        q = primitives(h, self.x, self.gravity)
        self.assertAlmostEqual(float(q[0, 2]/q[0, 0]), model.temperature)
        np.testing.assert_allclose(h-u+(a-c).sum(0)[:, :4], [[0., 0., -t.mix_radiated, 0.]], atol=2.e-15)

    def test_cutoff_is_relative_to_each_launch_mass(self):
        u, c = self.pair(self.model)
        # Both have current mass .0005. Only the larger launch class dissolves.
        c = c.at[..., 4].set(c[..., 0]/.0005)
        h, a, t, _ = self.step(u, c, 0., self.model)
        np.testing.assert_allclose(h, u+c[1, :, :4])
        np.testing.assert_array_equal(a[0], c[0])
        np.testing.assert_array_equal(a[1], 0.)
        self.assertEqual(t.cloud_destroyed, c[1, 0, 4])

    def test_transport_tail_with_underflowed_count(self):
        model = replace(self.model, mass=Sizes([1., 1.e6], [.7, .3]))
        u, c = self.pair(model)
        c = c.at[1].multiply(1.e-302)
        c = c.at[1, :, 4].set(0.)
        _, a, t, _ = self.step(u, c, .001, model)
        np.testing.assert_array_equal(a[1], 0.)
        self.assertGreater(float(a[0, 0, 0]), 0.)
        self.assertEqual(t.cloud_dissolved, c[1, 0, 0])
