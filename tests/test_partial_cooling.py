"""Mass capture and the enthalpy radiated by escaping parcels."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, rates
from rincewind.multiphase import CP, exchange_cells, frequency_cells
from rincewind.physics import GAMMA, Cooling


class PartialCooling(unittest.TestCase):
    # Unit radius, density contrast 100, mixing time 5, escape time 25.
    m = 4.*np.pi*100./3.
    q = jnp.array([[1., 2., 100.]])
    C = jnp.array([[m, 0., CP*m, 0., 1.]])
    H = 2.*4.*np.pi*.2
    model = Clouds(0., 0., m, 1., law=MixingParcel(partial_cooling=True))

    def test_uniform_emission(self):
        # Lambda proportional to T gives uniform cooling along an isobar.
        # Tc=1, Tmix=10, dT/dt=-9/25. The trip takes one escape time.
        table = Cooling.power_law(.009, 1., 1.)
        for fixed, p, release in [(False, .5, np.log(2.)), (True, np.exp(-1.), 1.-np.exp(-1.))]:
            law = replace(self.model.law, deterministic=fixed)
            model = replace(self.model, law=law)
            r = rates(self.q, self.C, model, table)
            np.testing.assert_allclose(r.grow, self.H*p)
            np.testing.assert_allclose(r.loss, 10.*self.H*(1.-p))
            np.testing.assert_allclose(r.partial, (release-p)*self.H*CP*99.)
            binary = replace(model, law=replace(law, partial_cooling=False, cooling_path=True))
            base = rates(self.q, self.C, binary, table)
            np.testing.assert_array_equal(r[:8], base)
            np.testing.assert_array_equal(base.partial, 0.)
            archive = {"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()}
            self.assertEqual(Clouds.from_run(archive), model)

    def test_inaccessible_floor_and_callback_bounds(self):
        # The cutoff halfway through the trip prevents capture, but the
        # parcel releases some energy before returning to the wind.
        table = Cooling.power_law(.009, 1., 5.5)
        r = rates(self.q, self.C, self.model, table)
        np.testing.assert_array_equal(r.grow, 0.)
        np.testing.assert_allclose(r.loss, 10.*self.H)
        np.testing.assert_allclose(r.partial, self.H*np.log(1.5)*CP*99.)

        # Clip total heat between that of captured mass and the heat
        # available from all the hot material entering the layer.
        for release, extra in ((.3, 0.), (2., .5)):
            fields = lambda s: dict(inv_cool=.01, inv_capture=.04, release=release)
            r = rates(self.q, self.C, self.model, None, fields=fields)
            np.testing.assert_allclose(r.grow, self.H/2.)
            np.testing.assert_allclose(r.partial, self.H*extra*CP*99.)
        with self.assertRaisesRegex(ValueError, 'release'):
            rates(self.q, self.C, self.model, None, fields=lambda s: dict(inv_capture=.1))

    def test_hot_cooling_without_mass_exchange(self):
        # Prescribe a constant flux X of hot mass equivalents that lose
        # their excess enthalpy but escape. d(Th-Tc)/dt = -gamma X (Th-Tc)/Mh.
        model = replace(self.model, mass=1., f_mix=0., c_drag=0.)
        V = jnp.ones(1)
        KL = jnp.array([[.18, .36]])  # sigma=0.6, driving length=2
        U = jnp.array([[1., 0., 6.18, 1.]])
        C = jnp.array([[1., 0., CP, 0., 1.]])
        X = .1

        def fields(s):
            H = 6.*s.M/s.chi * .1/s.radius
            return dict(inv_cool=.01, inv_capture=0.,
                        release=(X/H)*(s.sigma/.6)*(s.driving_length/2.))

        kw = dict(KL=KL, fields=fields)
        freq = frequency_cells(U, C, V, 0.*V, model, **kw)
        np.testing.assert_allclose(freq, GAMMA*X)

        @jax.jit
        def evolve(n):
            def step(i, state):
                u, c, energy, partial = state
                u, c, b, _ = exchange_cells(u, c, V, 0.*V, 2./n, model, **kw)
                return u, c, energy+b.radiation, partial+b.partial
            return jax.lax.fori_loop(0, n, step, (U, C, 0.*V, 0.*V))

        errors = []
        for n in (8, 16):
            u, c, E, partial = evolve(n)
            np.testing.assert_array_equal(c, C)
            np.testing.assert_array_equal(E, partial)
            np.testing.assert_allclose(u.at[:, 2].add(E), U, atol=5.e-15)
            expected = 4.5*(-np.expm1(-2.*GAMMA*X))
            errors.append(abs(float(E[0])-expected))
        self.assertGreater(errors[0]/errors[1], 3.9)
        self.assertLess(errors[1], 1.e-4)

    def test_two_streams_with_eddies_and_passives(self):
        from rincewind.clouds import Sizes, sphere_measure
        from rincewind.population import Sectional

        sizes = Sizes([1., 2.], [.5, .5]).resolve_velocity([0.])
        law = MixingParcel(stretch=1., deterministic=True, partial_cooling=True)
        model = replace(self.model, mass=sizes, law=law, population=Sectional(.1, .3))
        V, phi = jnp.array([100.]), jnp.array([-4.])
        KL = jnp.array([[18., 36.]])
        U = jnp.array([[100., 0., 818., 100., 100., 0.]])
        C = jnp.array([[[1., -2., CP-2., 0., 1., 0., 1.]],
                       [[0.]*7], [[0.]*7],
                       [[2., 4., 2.*(2.*CP-2.), 0., 1., 0., 2.]]])

        def fields(s):
            return dict(inv_cool=1., inv_capture=law.escape_rate(s, model), release=.7)

        kw = dict(KL=KL, confinement=True, surface=sphere_measure(C), fields=fields,
                  temperature=jnp.array([[1.], [1.], [1.], [2.]]))
        gas, cold, b, peak = exchange_cells(U, C, V, phi, .005, model, **kw)
        self.assertLess(peak, model.step_fraction)
        for term in (b.grow, b.loss, b.partial, b.dropout, b.fragment, b.coagulate):
            self.assertGreater(term.sum(), 0.)
        self.assertGreater(b.radiation.sum(), b.partial.sum()+b.dropout.sum())
        total_loss = b.radiation.sum(0)+b.collision_loss+b.projection_loss
        delta = (cold-C).sum(0)
        net = gas-U+jnp.column_stack((delta[:, :4], delta[:, 5:]))
        np.testing.assert_allclose(net.at[:, 2].add(total_loss), 0., atol=1.e-13)
        np.testing.assert_allclose(b.KL[:, 0]+b.dropout.sum(0), KL[:, 0])

    def test_escaping_parcels_emit_without_condensation(self):
        from rincewind.emission import emission
        from rincewind.observables import Units

        units = Units(1., 100., 1.e6)
        number = .001
        run = dict(edges=np.array([[1., 4.]]), q=np.array([[[1., 2., 100., 1.]]]),
                   cold_U=number*np.asarray(self.C[None]), t=np.array([.2]),
                   cooling=np.array([[5.5, .009*5.5], [11., .009*11.]]))
        run.update({"cloud_"+k: v for k, v in self.model.metadata().items()})
        out = emission(run, [0., 4.], [-300., 300.], units=units, mix_fraction=1.)
        power = number*self.H*np.log(1.5)*CP*99.*units.luminosity_erg_s
        np.testing.assert_allclose(out["shell_luminosity"][0, 0], power)
        np.testing.assert_allclose(out["component_luminosity"][0].sum(), power)
