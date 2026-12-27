"""Independent mass and signed velocity moments of pressureless cloud streams."""

from dataclasses import replace
from io import BytesIO
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind import kinetic
from rincewind.clouds import Clouds, Sizes, local
from rincewind.cold_flow import transport_step, velocity
from rincewind.population import Sectional
from rincewind.radial import volumes


def row(m, v, count=1., wind=0., hc=.25):
    return np.asarray(count)[..., None]*np.array([m, m*v, m*(hc+.5*v*v), m*wind, 1.])


def states(model, volume):
    q = jnp.tile(jnp.array([1., 0., 10.*model.temperature, 0.]), (len(volume), 1))
    return lambda c, t: local(q, c, model, None, time=t, volume=volume)


def rates(split, merger):
    def kernel(s, model, cooling):
        return split, merger
    kernel.sectional = True
    return kernel


def crossing(resolved, n=64):
    """Two tagged packets cross in a spherical flow with all events disabled."""
    x = np.linspace(1., 2., n+1)
    r = .5*(x[:-1]+x[1:])
    sizes = Sizes([1.], [1.])
    if resolved:
        sizes = sizes.resolve_velocity([0.])
    model = Clouds(0., 0., sizes, .1, population="sectional")
    C = np.zeros((len(sizes.masses), n, 5))
    for v in (-1., 1.):
        packet = np.maximum(.05-abs(r-(1.5-.18*v)), 0.)
        C[-1 if v > 0. else 0] += row(1., v, packet/packet.sum(), wind=v > 0.)
    fields = states(model, volumes(x))
    dt = .36/(2*n)

    def step(i, state):
        c, total, ok = state
        s = transport_step(c, x, x, dt, jnp.zeros_like(c), (0., 1.), .25, True)
        c, loss = kinetic.rebin(s.C, model)
        c, events, _ = kinetic.advance(c, dt, model, None, fields)
        tally = jnp.stack((s.merged, loss+events.projection_loss, events.collision_loss, events.coagulate))
        return c, total+tally.sum(1), ok & s.ok

    c, losses, ok = jax.lax.fori_loop(0, 2*n, step, (C, jnp.zeros(4), True))
    m, wind = c[..., 0], c[..., 3]
    crossed = jnp.where(r > 1.5, wind, m-wind).sum()/2.
    return crossed, losses, ok


def mergers(nv, nm=8, steps=32):
    """Constant pair kernel. The exact kinetic energy at t=1/2 is 1/3."""
    speeds = np.linspace(-1., 1., nv)
    sizes = Sizes(np.arange(1., nm+1), [1.]+[0.]*(nm-1))
    sizes = sizes.resolve_velocity(.5*(speeds[1:]+speeds[:-1]))
    model = Clouds(0., 0., sizes, .1, population=rates(0., 2.))
    C = np.zeros((nm*nv, 1, 5))
    C[0, 0], C[nv-1, 0] = row(1., -1., .5), row(1., 1., .5, wind=1.)
    fields = states(model, jnp.ones(1))

    def step(i, state):
        c, total = state
        c, events, _ = kinetic.advance(c, .5/steps, model, None, fields)
        return c, total+jnp.array(events)[:, 0]

    c, events = jax.lax.fori_loop(0, steps, step, (C, jnp.zeros(4)))
    bulk = .5*(c[..., 0]*velocity(c)**2).sum()
    return bulk, events, c.sum((0, 1))


class VelocityBins(unittest.TestCase):
    def test_launch_and_snapshot(self):
        base = Sizes([1., 4.], [.2, .8], [(1., 1.1), (1.1, 1.3)])
        sizes = base.resolve_velocity([-2., 0., 2.], launch=2.)
        np.testing.assert_array_equal(sizes.pivots, base.masses)
        np.testing.assert_array_equal(sizes.weights, [0., 0., 0., .2, 0., 0., 0., .8])
        np.testing.assert_array_equal(sizes.annuli, np.repeat(base.annuli, 4, axis=0))
        model = Clouds(1., 2., sizes, .1, population="sectional")
        idx = kinetic._bin(jnp.array([.01, 1., 2., 20.]), jnp.array([-20., -2., 0., 20.]), model)
        np.testing.assert_array_equal(idx, [0, 1, 6, 7])
        archive = BytesIO()
        np.savez(archive, **{"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()})
        archive.seek(0)
        with np.load(archive) as run:
            self.assertEqual(Clouds.from_run(run), model)
        with self.assertRaisesRegex(ValueError, "launch"):
            replace(model, velocity=1.)
        for bad in ([], [0., 0.], [1., -1.], [np.nan]):
            with self.assertRaises(ValueError):
                base.resolve_velocity(bad)

    def test_rebin_pools_only_streams_in_the_same_rectangle(self):
        sizes = Sizes([1., 4.], [1., 0.]).resolve_velocity([0.])
        model = Clouds(0., 0., sizes, .1, population="sectional")
        c = jnp.array([row(4., -2.), row(4., 1.), row(1., 2.), row(4., 3.)])[:, None]
        result, loss = kinetic.rebin(c, model)
        np.testing.assert_allclose(result[:, 0], [np.zeros(5), row(1., 2.), row(4., -2.),
                                                row(4., 2., count=2.)])
        np.testing.assert_allclose(loss, 4.)

    def test_daughters_and_unequal_mass_products(self):
        sizes = Sizes([1., 3., 4.], [1., 0., 0.]).resolve_velocity([0., 1.])
        model = Clouds(0., 0., sizes, .1, population=rates(.4, 1.))
        c = jnp.zeros((9, 1, 5)).at[0, 0].set(row(1.1, -3.)).at[5, 0].set(row(3.2, 2.))
        s = states(model, jnp.ones(1))(c, 0.)
        c, events, _ = kinetic._stage(c, s, .02, model, None)
        np.testing.assert_allclose(c[2, 0], row(1.6, 2., 2*.4*.02))
        v = (-3.*1.1+2.*3.2)/4.3
        np.testing.assert_allclose(c[7, 0], row(4.3, v, .02))
        np.testing.assert_allclose(events.collision_loss, .02*.5*(1.1*3.2/4.3)*5.**2)
        np.testing.assert_allclose(events.projection_loss, 0., atol=1.e-14)

    def test_split_matches_full_pair_update(self):
        sizes = Sizes([1., 2., 4.], [1., 0., 0.]).resolve_velocity([0.])
        split = Sectional(fragment_efficiency=.5)
        model = Clouds(0., 0., sizes, .1, population=split)
        c = jnp.array([row(m, v*m, wind=.1*m) for m in sizes.pivots for v in (-1., 1.)])[:, None]
        # A material tracer and an extensive surface moment accompany each donor.
        c = jnp.concatenate((c, .3*c[..., :1], c[..., :1]**(2/3)), axis=-1)
        fields = states(model, jnp.ones(1))

        def generic(s, model, cooling):
            return split(s, model, cooling)
        generic.sectional = True

        fast = kinetic.advance(c, .02, model, None, fields)
        full = kinetic.advance(c, .02, replace(model, population=generic), None, fields)
        self.assertGreater(fast[1].projection_loss[0], 0.)
        for a, b in zip(jax.tree.leaves(fast), jax.tree.leaves(full)):
            np.testing.assert_allclose(a, b, atol=1.e-14, rtol=1.e-14)
        no_events = replace(model, population=Sectional())
        same, ledger, peak = kinetic.advance(c, .02, no_events, None, fields)
        np.testing.assert_array_equal(same, c)
        self.assertEqual(peak, 0.)
        np.testing.assert_array_equal(ledger, 0.)

    def test_counterstreams_without_mergers(self):
        coarse, pooled, ok = crossing(False)
        self.assertTrue(ok)
        fine, separate, ok = crossing(True)
        self.assertTrue(ok)
        self.assertLess(coarse, .6)
        self.assertGreater(fine, .95)
        self.assertGreater(pooled[0], .95)
        np.testing.assert_allclose(pooled[1:], 0., atol=1.e-14)
        np.testing.assert_allclose(separate, 0., atol=1.e-14)

    def test_refining_velocity_converges_to_exact_energy(self):
        projection = []
        for nv in (2, 5, 9):
            bulk, (_, count, collision, loss), total = mergers(nv)
            np.testing.assert_allclose(count, 1/3, atol=3.e-5)
            np.testing.assert_allclose(total, [1., 0., bulk+.25, .5, 1.-count], atol=2.e-14)
            np.testing.assert_allclose(bulk+collision+loss, .5, atol=2.e-14)
            projection.append(loss)
        np.testing.assert_array_less(projection[1:], projection[:-1])
        self.assertLess(projection[-1], 2.e-4*projection[0])
        self.assertAlmostEqual(bulk, 1/3, delta=2.e-5)

    def test_cgs_count_underflow(self):
        m, v, T = 1.e37, 3.e7, 1.e12  # g, cm/s, erg/g
        sizes = Sizes([.5*m, m, 2*m], [0., 1., 0.])
        model = Clouds(0., 0., sizes, T, population=rates(1.e-15, 1.e47))
        N = [1.e-150, 1.e-154, 1.e-280, 1.e-306, 1.e-300]
        C = jnp.zeros((3, len(N), 5)).at[1].set(row(m, v, N, hc=2.5*T))
        # Transport may have erased N before M and p in an existing tail.
        C = C.at[1, -1, 4].set(0.)
        fields = states(model, jnp.full(len(N), 1.e60))
        _, partner = kinetic.hazards(fields(C, 0.), model, None)
        np.testing.assert_allclose(partner[1, 1, 2], 1.e-293, rtol=1.e-13, atol=0.)
        advance = jax.jit(lambda c: kinetic.advance(c, 5.e11, model, None, fields))
        after, events, _ = advance(C)
        self.assertGreater(after[2, 0, 4], 0.)
        np.testing.assert_array_equal(after[2, 1:], 0.)
        np.testing.assert_array_equal(after[0, 3:], 0.)
        np.testing.assert_array_equal(after[:, -1], C[:, -1])
        np.testing.assert_array_equal(events.projection_loss[-1], 0.)
        np.testing.assert_array_equal(after[:, :-1, 4] > 0., after[:, :-1, 0] > 0.)
        np.testing.assert_allclose(after[..., 2], after[..., 0]*(2.5*T+.5*v*v), atol=0., rtol=1.e-14)

    def test_rare_partner_resolved_over_a_long_step(self):
        m, v, T = 1.e37, 3.e7, 1.e12
        sizes = Sizes([m, 2*m, 3*m], [1., 0., 0.])
        K = 1.e47*jnp.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
        model = Clouds(0., 0., sizes, T, population=rates(0., K[..., None]))
        c = jnp.array([row(m, v, 1.e-300, hc=2.5*T), row(2*m, -v, hc=2.5*T), np.zeros(5)])[:, None]
        fields = states(model, jnp.array([1.e60]))
        step = jax.jit(lambda c: kinetic._stage(c, fields(c, 0.), 1.e12, model, None))
        c, events, _ = step(c)
        np.testing.assert_allclose(events.coagulate, 1.e-301, atol=0., rtol=2.e-15)
        np.testing.assert_allclose(c[2, 0], row(3*m, -v/3, 1.e-301, hc=2.5*T), atol=0., rtol=1.e-13)

    def test_opposite_cgs_momenta_on_a_bin_edge(self):
        # Fusing the multiply and add in mi*vi + mj*vj can put the two
        # ordered halves of an exactly stationary product on opposite sides.
        m, v, T = 1.13e37, 2.35e7, 1.e12
        sizes = Sizes([m, 2*m], [1., 0.]).resolve_velocity([0.])
        K = jnp.zeros((4, 4, 1)).at[0, 1].set(1.e47).at[1, 0].set(1.e47)
        model = Clouds(0., 0., sizes, T, population=rates(0., K))
        c = jnp.array([row(m, -v, hc=2.5*T), row(m, v, hc=2.5*T), np.zeros(5), np.zeros(5)])[:, None]
        fields = states(model, jnp.array([1.e60]))
        stage = jax.jit(lambda c: kinetic._stage(c, fields(c, 0.), 1.e12, model, None))
        after, events, _ = stage(c)
        np.testing.assert_array_equal(after[2], 0.)
        np.testing.assert_allclose(velocity(after)[3]/v, 0., atol=2.e-16)
        np.testing.assert_allclose(after[3, 0, [0, 2, 4]], [.2*m, .5*m*T, .1], rtol=1.e-13)
        np.testing.assert_allclose(events.collision_loss, .1*m*v*v)
