"""Track only launch material that has never left the cold phase."""

from dataclasses import dataclass, replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.cloud_sources import CP, exchange_cells
from rincewind.clouds import Clouds, Exchange, Sizes, local, sphere_measure
from rincewind.emission import shell_luminosity
from rincewind.observables import Units
from rincewind.population import Sectional
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen
from rincewind.wind import simulate


@dataclass(frozen=True)
class Recycling:
    grow: float = 1.
    loss: float = 1.
    stretch: float = 0.
    retained_mass = True

    def __call__(self, s, model, cooling):
        original = s.retained*s.M
        return Exchange(self.grow*original, self.loss*original)

    def stretch_rate(self, s, grow, loss):
        return self.stretch

    def mixing_area(self, retained, shape):
        return (2.-retained)*shape


class RetainedMass(unittest.TestCase):
    model = Clouds(0., 0., 1., 1., law=Recycling())
    # No wind in either phase. The last column tracks all launch material,
    # including gas that has left and re-entered a cloud.
    gas = jnp.array([[10., 0., 150., 0., 0.]])
    cold = jnp.array([[1., 0., CP, 0., 1., 1.]])

    def test_opt_in_and_bounds(self):
        q = jnp.array([[1., 0., 10., 0.]])
        self.assertIsNone(local(q, self.cold, replace(self.model, law="fb22"), None).retained)
        with self.assertRaisesRegex(ValueError, "retained_mass"):
            local(q, self.cold, self.model, None)
        with self.assertRaisesRegex(ValueError, "fixed population"):
            replace(self.model, population="breakup_coagulation")
        for mass in (-.1, 1.1):
            s = local(q, self.cold, self.model, None, retained_mass=jnp.array([mass]))
            self.assertTrue(jnp.isnan(s.retained[0]))
        s = local(q, 0.*self.cold, self.model, None, retained_mass=jnp.zeros(1))
        assert_array_equal(s.retained, 0.)

    def test_balanced_recycling_is_second_order(self):
        # M=1 and dR/dt=-R², so R(1)=1/2. The ordinary passive returns
        # with recaptured atmosphere, whereas the surviving inventory cannot.
        @jax.jit
        def solve(n):
            def step(i, state):
                u, c, R = state
                u, c, b, _ = exchange_cells(u, c, jnp.ones(1), 0., 1./n, self.model,
                                            retained_mass=R)
                return u, c, b.retained_mass
            return jax.lax.fori_loop(0, n, step, (self.gas, self.cold, self.cold[:, 0]))

        errors = []
        for n in (32, 64, 128):
            u, c, R = solve(n)
            errors.append(abs(float(R[0])-.5))
            assert_array_equal(c[:, 0], 1.)
            assert_array_equal(c[:, 3], 0.)
            assert_allclose(u[:, -1]+c[:, -1], 1., rtol=1.e-13)
            self.assertGreater(c[0, -1], R[0])
        assert_allclose(np.array(errors[:-1])/errors[1:], 4., atol=.12)

    def test_stripping_and_remnant(self):
        model = replace(self.model, law=Recycling(grow=0.))
        c = jnp.concatenate((self.cold, self.cold.at[:, 4].set(100.)))
        u = jnp.repeat(self.gas, 2, axis=0)
        _, after, b, peak = exchange_cells(u, c, jnp.ones(2), 0., .05, model,
                                           retained_mass=.3*c[:, 0])
        self.assertLess(peak, model.step_fraction)
        self.assertGreater(b.remnant[1, 0], 0.)
        self.assertGreater(after[0, 0], 0.)
        self.assertLess(after[0, 0], 1.)
        assert_allclose(b.retained_mass, .3*after[:, 0], rtol=1.e-14)

    def test_temperature_switch_keeps_the_surviving_inventory(self):
        model = replace(self.model, mass=Sizes([1., 1.], [.5, .5]), law=Recycling(grow=2.))
        T = jnp.array([[.9], [1.]])
        c = jnp.stack((self.cold, self.cold)).at[..., 2].set(CP*T)
        u = self.gas.at[:, 2].set(15.*1.0002)
        _, after, b, peak = exchange_cells(u, c, jnp.ones(1), 0., .02, model,
                                           temperature=T, retained_mass=c[..., 0])
        self.assertLess(peak, model.step_fraction)
        self.assertGreater(b.grow[1, 0], 0.)
        self.assertGreater(b.grow[0, 0], b.grow[1, 0])
        # G = 2L, so d(RM)/dt = 0 even when the warmer stream stops first.
        assert_allclose(b.retained_mass*after[..., 0], 1., rtol=1.e-14)

    def test_moving_mesh_launch_and_capture(self):
        sizes = Sizes([1.e-6, 2.e-6], [.3, .7])
        model = Clouds(.0001, .3, sizes, .001, law=Recycling(loss=0., stretch=1.))
        run = simulate(rho0=.01, p0=.001, clouds=model, turbulence=Cascade(), confinement=True,
                       n=16, frames=1, end=.005, cooling=None,
                       cold_profile=lambda r: np.column_stack((.002*(r < .1), np.full_like(r, .3))))
        M = run["cold_classes"][..., 0]
        R = run["cloud_retained_mass"]
        self.assertTrue(np.any(run["edges"][-1] != run["edges"][0]))
        assert_array_equal(R[0], M[0])
        self.assertTrue(np.all((0. <= R) & (R <= M)))
        expected = R[0].sum(-1)+np.array(sizes.weights)*model.mdot*run["t"][-1]
        assert_allclose(R[-1].sum(-1), expected, rtol=2.e-12)
        self.assertGreater(M[-1].sum(), R[-1].sum())
        power = shell_luminosity(run, units=Units(1., 1., 1.), model=model)
        self.assertGreater(power.sum(), 0.)
        half = dict(run, cloud_retained_mass=.5*R)
        assert_allclose(shell_luminosity(half, units=Units(1., 1., 1.), model=model), .5*power)

    def test_layered_exchange_uses_bulk_retention(self):
        radius = 1.e18
        law = Recycling(1.e-11, 1.e-11, 2.e-11)
        sizes = Sizes([1.e29, 2.e29], [.4, .6])
        clouds = Clouds(1.e18, 0., sizes, 7.e11, law=law)
        medium = Medium(clouds=clouds, layers=2, exchange_depth=.1,
                        turbulence=Cascade(.1, radius/10))
        wind = Wind([0., radius, 2.*radius], radius, hydrogen(), medium=medium, self_light=False)
        start = wind.initial(.2, 2.e6, clouds=CloudSeed(1.e-26), eddies=(1.e6, radius/10))
        assert_array_equal(start.medium.retained_mass, start.medium.cold[..., 0])
        dt = 1.e8
        state = wind.advance(start, dt)
        self.assertEqual(state.steps, 1)
        c = state.medium.cold
        assert_allclose(c[..., 0].sum(), start.medium.cold[..., 0].sum()+dt*clouds.mdot)
        q = wind.phases(state)
        fraction = q["cloud_retained_mass"]/c[..., 0]
        x = dt*law.loss
        assert_allclose(fraction, np.exp(-x*np.exp(-.5*x)), rtol=1.e-13)
        assert_allclose(q["elements"][..., 0], q["mass"], rtol=2.e-12)
        sphere = 4.*np.pi*q["cloud_radius"]**2*c[..., 4]
        shape = state.medium.surface/sphere_measure(c)
        assert_allclose(q["interface_area"], sphere*law.mixing_area(fraction, shape))


class SectionalRetention(unittest.TestCase):
    def test_pressure_on_the_rebinned_heads(self):
        sizes = Sizes([1.], [1.]).resolve_velocity([.96])
        model = Clouds(0., 0., sizes, 1., law=CloudTail(stretch=0.),
                       population=Sectional(), f_mix=0., f_cool=0.)
        # Both clouds start below the bin edge. Pressure on the combined
        # head accelerates them across it. Compare to a single pooled cloud stream.
        def row(v):
            return [1., v, CP+.5*v**2, 0., 1.]

        c = jnp.array([[row(.9)], [row(.95)]])
        hot = jnp.array([[10., 100., 650., 0.]])

        def step(model, c, R):
            return exchange_cells(hot, c, jnp.array([10.]), 0., .02, model, retained_mass=R)

        u, after, b, peak = step(model, c, jnp.array([[.1], [.7]]))
        fixed = replace(model, mass=1., population="fixed")
        gas, pooled, single, _ = step(fixed, 2.*jnp.array([row(.925)]), jnp.array([.8]))
        self.assertLess(peak, model.step_fraction)
        self.assertGreater(b.projection_loss[0], 0.)
        self.assertGreater(single.drag[0], 0.)
        assert_array_equal(after[0], 0.)
        assert_allclose(after[1], pooled, rtol=1.e-14)
        assert_allclose(u, gas, rtol=1.e-14)
        assert_allclose(b.retained_mass[:, 0], [0., .8])
        # Pooling alone would hide a negative original inventory.
        _, _, _, bad = step(model, c, jnp.array([[-.1], [.9]]))
        self.assertFalse(np.isfinite(bad))

    def test_split_and_merge_with_unequal_retention(self):
        sizes = Sizes([.5, 1., 2.], [0., 1., 0.]).resolve_velocity([0.])
        model = Clouds(0., 0., sizes, 1., law="cloud-tail", f_mix=0., f_cool=0., c_drag=0.,
                       population=Sectional(fragment_efficiency=.7, stick_probability=.9))
        # An ordinary passive equals the retained mass if hot exchange is off.
        c = jnp.zeros((6, 1, 6)).at[2, 0].set(jnp.array([1., -1., CP+.5, 0., 1., .1]))
        c = c.at[3, 0].set(jnp.array([1., 1., CP+.5, 0., 1., .7]))
        hot = jnp.array([[10., 0., 150., 0., 0.]])
        _, after, b, peak = exchange_cells(hot, c, jnp.array([10.]), 0., .005, model,
                                           retained_mass=c[..., -1], surface=sphere_measure(c))
        self.assertLess(peak, model.step_fraction)
        self.assertGreater(b.fragment[0], 0.)
        self.assertGreater(b.coagulate[0], 0.)
        self.assertGreater(b.collision_loss[0], 0.)
        self.assertGreater(after[:2, :, 0].sum(), 0.)
        self.assertGreater(after[4:, :, 0].sum(), 0.)
        self.assertTrue(np.all(b.surface >= sphere_measure(after)))
        assert_allclose(after[..., 0].sum(), 2., rtol=1.e-14)
        assert_allclose(b.retained_mass.sum(), .8, rtol=1.e-14)
        assert_allclose(b.retained_mass, after[..., -1], rtol=1.e-14)

    def test_cloud_tail_with_layered_chemistry_and_fragmentation(self):
        radius = 1.e18
        sizes = Sizes([5.e28, 1.e29], [0., 1.]).resolve_velocity([100.])
        clouds = Clouds(0., 0., sizes, 7.e11, law=CloudTail(cooling_fraction=.98),
                        population=Sectional(fragment_efficiency=.5))
        medium = Medium(clouds=clouds, layers=2, exchange_depth=.2, slip_heat=1.)
        wind = Wind([0., radius, 2.*radius], radius, hydrogen(), medium=medium, self_light=False)
        seed = CloudSeed([[0.], [0.], [1.e-26], [0.]])
        start = wind.initial(.2, 2.e6, 1.e7, clouds=seed)
        end = wind.advance(start, 1.e9)
        t = wind.transfers(end)
        for key in ("growth", "shedding", "splits"):
            self.assertGreater(t[key], 0.)
        c, R = end.medium.cold, end.medium.retained_mass
        self.assertGreater(R[1].sum(), 0.)  # Fast daughters
        self.assertLess(R.sum(), start.medium.retained_mass.sum())
        self.assertTrue(np.all((0. <= R) & (R <= c[..., 0])))
        self.assertGreater((c[..., 0]-R).sum(), 0.)
        self.assertTrue(np.all(end.medium.surface >= sphere_measure(c)))
        q = wind.phases(end)
        assert_allclose(q["elements"][..., 0], q["mass"], rtol=2.e-12)
        self.assertTrue(np.all(q["temperature"][q["mass"] > 0.] > 0.))
        residual = wind.residuals(end)
        for i, key in enumerate(("mass", "momentum", "energy")):
            assert_allclose(residual[key]/start.initial[i], 0., atol=2.e-12)
