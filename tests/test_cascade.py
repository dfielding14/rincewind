"""An isotropic turbulent reservoir in cgs or dimensionless units."""

from collections import namedtuple
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind import cascade as c


Grid = namedtuple("Grid", "edge center volume area phi")
step = jax.jit(c.step, static_argnames=("model",))
advect = jax.jit(c.advect)


def planar(n):
    x = jnp.arange(n+1.)
    return Grid(x, x[1:]-.5, jnp.ones(n), jnp.ones(n+1), jnp.zeros(n))


class Cascade(unittest.TestCase):
    def test_stellar_and_wake_power_share_one_length_moment(self):
        for args in (dict(fraction=1.), dict(fraction=.2), dict(mixing=-1.), dict(growth=np.nan)):
            with self.assertRaises(ValueError):
                c.Cascade(**args)
        model = c.Cascade(fraction=.1, length=1.e20, growth=.5)
        mass = np.full(2, 2.e35)
        stars = model.fraction*np.array([0., 1.e51])
        KL = c.inject(stars, model.length) + c.inject(3.*stars, 1.e18)
        k, L = c.fields(mass, KL)
        np.testing.assert_allclose(L, [0., 2.575e19])
        np.testing.assert_allclose(c.speed(k, L, L/8.), .5*np.sqrt(2.*k))
        dt = L[1]/np.sqrt(2.*k[1])
        after, heat = c.decay(model, mass, KL, dt)
        ka, La = c.fields(mass, after)
        np.testing.assert_allclose(ka, k*2.75**(-10./7.))
        np.testing.assert_allclose(La, L*2.75**(2./7.))
        np.testing.assert_allclose(after[:, 0]+heat, KL[:, 0], rtol=2.e-15)
        np.testing.assert_array_equal(after[0], 0.)

    def test_compression_across_mach_ten_shock_is_adiabatic(self):
        # Across a stationary shock the mass flux and the two advected
        # invariants per unit mass are constant, even inside a smeared jump.
        g = planar(16)
        rho = 1.+(400./103.-1.)*jax.nn.sigmoid(2.*(g.center-8.))
        U = jnp.stack((rho, 10.+0.*rho, 100.+0.*rho, rho), axis=1)
        KL = c.inject(.01*rho**(5./3.), 1./jnp.cbrt(rho))
        flow = jnp.full(17, 10.)
        a, escaped, work = advect(g, U, KL, flow, .015, g.volume)
        b, escaped2, work2 = advect(g, U, a, flow, .015, g.volume, (g, U, KL))
        np.testing.assert_allclose(b, KL, rtol=4.e-15)
        self.assertGreater(escaped[0], 0.)
        np.testing.assert_allclose((work+work2).sum(), escaped[0]+escaped2[0], rtol=1.e-12)

    def test_moving_material_cells_exchange_work_without_mass_transfer(self):
        g = planar(6)
        a = jnp.geomspace(.5, 2., 6)
        U = jnp.ones((6, 4))
        KL = c.inject(.2*U[:, 0], 3.)
        flow = jnp.zeros(7)
        after, escaped, work = advect(g, U, KL, flow, 1., g.volume*a**3)
        k, L = c.fields(U[:, 0], after)
        np.testing.assert_allclose(k, .2/a**2, rtol=2.e-15)
        np.testing.assert_allclose(L, 3.*a, rtol=2.e-15)
        np.testing.assert_allclose(work, after[:, 0]-KL[:, 0])
        np.testing.assert_array_equal(escaped, 0.)

    def test_advected_length_step_stays_bounded_on_an_energy_ramp(self):
        # Independent slopes for the two invariants overshoot the long scale.
        g = planar(6)
        U = jnp.ones((6, 4))
        KL = c.inject(.05*jnp.arange(6), jnp.where(g.center < 3., .2, .1))
        after, _, _ = advect(g, U, KL, jnp.ones(7), .35, g.volume)
        k, length = c.fields(U[:, 0], after)
        self.assertGreaterEqual(length[k > 0.].min(), .1-1.e-15)
        self.assertLessEqual(length.max(), .2+1.e-15)

    def test_no_heat_or_eddy_transport_upstream_despite_large_gradients(self):
        g = planar(16)
        x = g.center
        rho = jnp.where(x < 8., 1., 3.)
        v = 3./rho
        internal = .5*(rho+1.) + .01*x
        k = jnp.where(x < 4., 0., .01*x)
        U = jnp.stack((rho, rho*v, rho*(internal+.5*v*v), rho), axis=1)
        KL = c.inject(rho*k, x/10.)
        model = c.Cascade(decay=0., mixing=1.e6)
        new, eddies, H, _ = step(model, g, U, KL, .1)
        np.testing.assert_array_equal(H[:5], 0.)     # unperturbed stream
        np.testing.assert_array_equal(H[6:11], 0.)   # compression at face 8
        self.assertTrue(np.all(H[12:15, 1] < 0.))
        np.testing.assert_allclose(new[:, 2]-U[:, 2], -np.diff(H.sum(axis=1)), atol=1.e-15)
        np.testing.assert_allclose(eddies.sum(axis=0), KL.sum(axis=0), rtol=2.e-15)
        _, _, cap = c.links(model, g, U, KL)
        self.assertTrue(np.all(abs(H[1:-1]) <= .1*cap[:, :2]*(1.+1.e-14)))
        face = c.powers(model, g, U, KL)
        dt = 1.e-9
        _, _, H, _ = step(model, g, U, KL, dt)
        np.testing.assert_allclose(H[:, 1]/dt, face["turbulent_k_power"], atol=1.e-8)
        np.testing.assert_array_equal(H[face["turbulent_blocked"]], 0.)

    def test_added_mass_dilutes_eddies_without_shrinking_them(self):
        g = planar(4)
        U = jnp.ones((4, 4))
        KL = c.inject(jnp.ones(4), 2.)
        dm = 3.*U[:, 0]
        new, _, _ = advect(g, U.at[:, 0].add(dm), KL, jnp.zeros(5), 1.,
                            g.volume, (g, U, KL), added_mass=dm)
        np.testing.assert_allclose(new, KL, rtol=2.e-15)

    def test_reservoir_only_blocks_incoming_energy(self):
        g = planar(4)
        U = jnp.ones((4, 4))
        KL = c.inject(jnp.ones(4), 2.)
        for sign in (-1., 1.):
            a, F, work = c.advect(g, U, KL, sign*jnp.ones(5), .2, g.volume,
                                  reservoir=True, faces=True)
            incoming, outgoing = (0, -1) if sign > 0. else (-1, 0)
            np.testing.assert_array_equal(F[incoming], 0.)
            np.testing.assert_allclose(F[outgoing], sign*.2*KL[outgoing])
            np.testing.assert_allclose(a[:, 0]-KL[:, 0], work-jnp.diff(F[:, 0]))

    def test_adiabatic_limiter_conserves_total_energy_and_eddy_size(self):
        g = planar(6)
        # A hypothetical rarefaction leaves less total heat than the
        # extrapolated turbulent reservoir can supply at a single cell.
        U = jnp.tile(jnp.array([1., 2., 3., 0.]), (6, 1))
        KL = c.inject(jnp.full(6, .25), 3.)
        after = U.at[1, 2].set(2.1)
        limited, heat = c.pressure_limit((g, U, KL), (g, after, KL))
        k, L = c.fields(after[:, 0], limited)
        np.testing.assert_allclose(k, [.25, .025, .25, .25, .25, .25])
        np.testing.assert_allclose(k+heat, KL[:, 0])
        np.testing.assert_allclose(L, 3.)

    def test_transport_preserves_pressure_across_a_change_of_eddy_origin(self):
        g = planar(32)
        mass = jnp.ones(32)
        U = jnp.column_stack((mass, mass, 3*mass, mass))
        share = jnp.clip(g.center/13.-.6, 0., 1.)
        KL = jnp.column_stack((c.inject(1.-share, 2.), c.inject(share, .01*g.center)))
        flow = jnp.ones(33)
        a, _, _ = advect(g, U, KL, flow, .35, g.volume)
        b, flux, work = advect(g, U, a, flow, .35, g.volume, (g, U, KL))
        np.testing.assert_allclose(c.energy(b), 1., rtol=2.e-15)
        np.testing.assert_allclose(work, 0., atol=2.e-15)
        np.testing.assert_allclose(flux[0], 0., atol=2.e-15)
        self.assertGreater(b[16, 0], KL[16, 0])
        self.assertTrue(np.all(b[:, 2] >= 0.))

    def test_two_scales_decay_independently_and_supply_cloud_variance(self):
        model = c.Cascade(separate_wakes=True)
        mass = jnp.ones(5)*1.e31
        lengths = 1.e18*jnp.array([1., .01])
        K = 2.e13*mass
        KL = jnp.column_stack((c.inject(K, lengths[0]), c.inject(K, lengths[1])))
        radius = jnp.array([.001, .01, .1, 1., 3.])*1.e18
        eff = c.cloud_length(KL, radius)
        speed = c.speed(2.*K/mass, eff, radius)
        expected = sum(c.speed(K/mass, L, radius)**2 for L in lengths)
        np.testing.assert_allclose(speed**2, expected, rtol=2.e-14)
        dt = 1.e16/jnp.sqrt(2.*K/mass)
        final, heat = c.decay(model, mass, KL, dt)
        np.testing.assert_allclose(final[:, 0]/K, (1.+.0125)**-2.)
        np.testing.assert_allclose(final[:, 2]/K, 2.25**-2.)
        np.testing.assert_allclose(c.energy(final)+heat, c.energy(KL), rtol=3.e-15)

    def test_both_populations_share_one_pressure_limit(self):
        g = planar(4)
        U = jnp.tile(jnp.array([1., 2., 3., 0.]), (4, 1))
        KL = jnp.tile(jnp.array([.3, .6, .1, .001]), (4, 1))
        after = U.at[1, 2].set(2.1)
        limited, heat = c.pressure_limit((g, U, KL), (g, after, KL))
        np.testing.assert_allclose(limited[1], .1*KL[1])
        np.testing.assert_allclose(c.energy(limited)+heat, .4)

    def test_two_transport_channels_share_the_available_flux(self):
        g = planar(16)
        x = g.center
        k = .1+.01*x
        wake = jnp.clip(.2*(x-4.), 0., .95)
        KL = jnp.column_stack((c.inject(k*(1.-wake), x), c.inject(k*wake, .01*x)))
        U = jnp.column_stack((jnp.ones(16), jnp.zeros(16), 1.+x+k, jnp.ones(16)))
        model = c.Cascade(decay=0., mixing=1.e6, separate_wakes=True)
        dt = .7
        gas, eddies, H, _ = step(model, g, U, KL, dt)
        _, _, cap = c.links(model, g, U, c.total(KL))
        self.assertTrue(np.all(abs(H[1:-1]) <= dt*cap[:, :2]*(1.+1.e-14)))
        self.assertTrue(np.all(gas[:, 2] > c.energy(eddies)))
        self.assertTrue(np.all(eddies >= 0.))
        np.testing.assert_allclose(eddies.sum(axis=0), KL.sum(axis=0), rtol=2.e-15)
        np.testing.assert_allclose(gas[:, 2], U[:, 2]-jnp.diff(H.sum(axis=1)))
        np.testing.assert_array_equal(eddies[:4, 2:], 0.)
        self.assertLess(H[4, 0], 0.)

    def test_mixing_preserves_uniform_pressure_where_stars_and_wakes_meet(self):
        g = planar(16)
        x = g.center
        k = .3+.1*jnp.sin(x)
        f = jnp.where(x < 8., 0., .8)
        KL = jnp.column_stack((c.inject(k*(1.-f), .25), c.inject(k*f, .002)))
        U = jnp.tile(jnp.array([1., 0., 1., 0.]), (len(x), 1))
        model = c.Cascade(decay=0., mixing=10., separate_wakes=True)
        gas, eddies, H, _ = step(model, g, U, KL, 1.)
        np.testing.assert_allclose(gas, U, rtol=1.e-15)
        self.assertGreater(abs(H[8, 0]), 0.)
        np.testing.assert_allclose(H[:, 0], -H[:, 1], atol=1.e-16)
        np.testing.assert_array_equal(eddies[:8, 2:], 0.)
        np.testing.assert_allclose(eddies[:, 1], .25*eddies[:, 0], rtol=1.e-14)
        np.testing.assert_allclose(eddies[:, 3], .002*eddies[:, 2], rtol=1.e-14)
