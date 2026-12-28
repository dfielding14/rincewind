"""Turbulent currents in the volume left open by clouds."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import cascade, flux_memory, radhydro as rh, stirred
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.physics import GAMMA
from rincewind.radhydro import compression, pores


def cylinder(n):
    x = jnp.linspace(0., 1., n+1)
    return stirred.Grid(x, .5*(x[1:]+x[:-1]), jnp.diff(x), jnp.ones(n+1), jnp.zeros(n))


class PorosityTests(unittest.TestCase):
    def test_require_both_memory_and_a_positive_delay(self):
        clouds = Clouds(0., 0., 1.e28, 8.e11)
        for t in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                rh.Displacement(1., porosity_lag=t)
        for memory, t in ((True, 0.), (False, 1.)):
            with self.assertRaisesRegex(ValueError, "porosity_lag"):
                rh.Medium(clouds=clouds, turbulence=cascade.Cascade(mixing=.2, flux_memory=memory),
                          displacement=rh.Displacement(1., porosity_lag=t))

    def test_crowded_winds_need_a_longer_response_time(self):
        # A lag of one eddy time gives a growing mode in both mixtures.
        for area, c2, sigma, delay in ((.1, .001, .5, None), (.05, .1, .1, np.array([1.e7]))):
            fraction = np.array([area, 1.-area])
            speeds2 = np.array([1., c2])
            bound = float(pores.floor(area, fraction @ speeds2, sigma**2, delay is not None))
            self.assertGreater(bound, 1.75)

            def growth(k, lag):
                modes = compression.pressure_block(np.zeros(2), fraction, speeds2, 1.e-6, k,
                                                   delay, sigma**2, (sigma, lag, 0.))
                return k*modes.imag.max()

            waves = np.geomspace(.01, 1.e3, 64)
            self.assertGreater(max(growth(k, 1.) for k in waves), 1.e-4)
            self.assertLess(max(growth(k, bound) for k in waves), 1.e-7)

    def test_short_waves_at_resonance_with_an_imposed_current(self):
        fraction, c2 = np.array([.8, .2]), np.array([1., .1])
        sigma = .5
        for H in (0., .3):
            j = .2*H*sigma/GAMMA
            crossing = .5*(np.sqrt(j*j+4.*sigma**2*.92)-j)
            # With independent cloud pressure the resonance shifts to sigma.
            for slip, tau in ((crossing, None), (sigma, np.array([.1]))):
                rates = []
                for k in (1.e4, 1.e5, 1.e6):
                    modes = compression.pressure_block(np.array([0., slip]), fraction, c2,
                                                       .01, k, tau, sigma**2, (sigma, 1., H))
                    rates.append(k*modes.imag.max())
                self.assertLess(max(rates), 0.)
                self.assertLess(np.ptp(rates), .1)

    def test_advect_a_contact_and_relax_the_opening(self):
        # Unit intrinsic wind density and cell volumes. The open fraction
        # equals wind mass even while a jump in filling crosses a face.
        mass = np.array([.99, .4, .4])
        F = .25*np.r_[mass[0], mass]
        stage = mass-np.diff(F)
        G = .25*np.r_[stage[0], stage]
        end = .5*(mass+stage-np.diff(G))
        z = pores.advect(jnp.log(mass), mass, stage, end, F, G)
        assert_allclose(jnp.exp(z), end, rtol=2.e-14)
        # With RMS speed and eddy size one, the lag time is 3 * .2 * 2.
        updated = pores.relax(.2, 2., z, .5, .5, 1., 1.2)
        assert_allclose(updated, np.log(.5)+(z-np.log(.5))/np.e, rtol=1.e-14)

    def test_drive_compares_energies_after_adiabatic_compression(self):
        g = cylinder(12)
        mass = g.volume
        offset = .5*g.center-.2
        heat = mass*jnp.exp(-2.*offset/3.)
        KL = cascade.inject(1.5*heat, jnp.exp(offset/3.))
        U = jnp.column_stack((mass, 0.*mass, 2.5*heat, mass))
        J = jnp.zeros((len(U), 3))
        law = cascade.Cascade(mixing=.2, flux_memory=True)

        def step(z):
            return flux_memory._transport(law, g, U, KL, J, .001, None, offset=z)

        new, mixed, current, sent = step(offset)
        assert_allclose(new, U, rtol=1.e-14)
        assert_allclose(mixed, KL, rtol=1.e-14)
        assert_allclose(current, 0., atol=1.e-15)
        assert_allclose(sent, 0., atol=1.e-17)
        original = step(None)
        self.assertGreater(np.abs(original[-1]).max(), 1.e-5)
        for a, b in zip(step(0.*mass), original):
            assert_array_equal(a, b)

    def test_length_gradient_survives_the_bound_on_eddy_sizes(self):
        g = cylinder(12)
        m = g.volume
        k, L, dt = 1.5, 2., .001  # Radial eddy speed equals one.
        KL = cascade.inject(k*m, L)
        U = jnp.column_stack((m, 0.*m, 3.5*m, m))
        law = cascade.Cascade(mixing=.2, flux_memory=True)
        for slope in (-.2, .2):
            offset = slope*g.center
            new, mixed, J, _ = flux_memory._transport(law, g, U, KL, jnp.zeros((12, 3)),
                                                      dt, None, offset=offset)
            d = flux_memory._waves(law, g, new, mixed, J, 0., None, offset=offset)[1]
            # Compression acts with exponent 1/3 on kL and 2/3 on k.
            rate = (d[:, 2]-L*d[:, 1])/dt
            assert_allclose(rate[2:-2], k*L*slope/3., rtol=.003)

    def test_capture_preserves_all_surviving_currents(self):
        g = cylinder(4)
        m = 2.*g.volume
        KL = m[:, None]*jnp.array([.5, .6, 1., 2.])
        U = jnp.column_stack((m, 0.*m, 2.5*m, m))
        J = m[:, None]*jnp.array([.02, .04, -.01, .003])
        law = cascade.Cascade(mixing=.2, flux_memory=True, separate_wakes=True)

        def currents(J, share, density=1.):
            hot = g._replace(volume=g.volume*share/density)
            gas = share*U.at[:, 2].multiply(density**(GAMMA-1.))
            mixed = cascade.adiabatic(share*KL, jnp.full_like(m, density))
            offset = jnp.full_like(m, np.log(1.2*share/density))
            d = flux_memory._waves(law, hot, gas, mixed, J, 0., None, offset=offset)[1]
            return d*density**(1./3.)  # j = sigma*d, initially sigma = 1

        # Remove 30% of the mass and volume. Compress the survivors
        # again before the opening estimate has had time to change.
        left = flux_memory.exchange(J, m, .7*m, .3*m, 0.*m, density=m/g.volume, KL=KL)
        for ratio in (1., 2.):
            assert_allclose(currents(left, .7, ratio), currents(J, 1.), rtol=2.e-13)

    def test_reference_current_uses_individual_energy_limits(self):
        g = cylinder(4)
        m = g.volume
        KL = cascade.inject(.01*m, 2.)
        U = jnp.column_stack((m, 0.*m, m, m))
        J = m[:, None]*np.sqrt(.02/3.)*jnp.array([.5, -.2, 0.])
        law = cascade.Cascade(mixing=.2, flux_memory=True)
        p = flux_memory.powers(law, g, U, KL, J, offset=0.*m)
        # The eddy current exceeds its bound by 20 even though the sum
        # of currents is allowed. Scale both by the same factor.
        self.assertTrue(np.all(p["turbulent_flux_clipped"]))
        assert_allclose(p["turbulent_signed_ratio"], .3/20., rtol=2.e-12)

    def test_shared_pressure_in_a_radiating_wind(self):
        self.check_wind(None)

    def test_independent_pressure_in_a_radiating_wind(self):
        self.check_wind(1./3.)

    def check_wind(self, delay):
        R = 3.e18
        clouds = Clouds(1.e18, 1.e6, 1.e28, 8.e11,
                        law=CloudTail(cooling_fraction=.98, overlap="ray"))
        model = rh.Medium(clouds=clouds, response=delay, layers=2, exchange_depth=.2,
                          skin_heat=.1, implicit=True, interface_light="path", slip_heat=1.,
                          displacement=rh.Displacement(1.e24, porosity_lag=1.),
                          turbulence=cascade.Cascade(.15, R/5, mixing=.2,
                                                     separate_wakes=True, flux_memory=True),
                          internal=rh.CloudTurbulence(1.e5), wake=Wake(fraction=.2))
        wind = rh.Wind(np.linspace(0., 2.*R, 9), R, rh.hydrogen(), medium=model,
                       mass=1.e19, power=2.e34, material_face=5, photons=1.e43)
        seed = rh.CloudSeed(np.linspace(1.e-23, 5.e-23, 8), velocity=1.e7, temperature=1.e4)
        start = wind.initial(1., 1.e6, 1.5e7, ions=[0., 1.], clouds=seed, eddies=(6.e6, R/5))
        state = wind.advance(start, 1.e9)
        p, phases = wind.profile(state), wind.phases(state)
        self.assertGreater(np.abs(p["turbulent_power"]).max(), 0.)
        self.assertGreater(np.abs(state.medium.J).max(), 0.)
        self.assertGreater(np.abs(p["transport_open_fraction"]+phases["filling"]-1.).max(), 1.e-4)
        self.assertFalse(np.any(p["turbulent_flux_clipped"]))
        self.assertEqual(len(wind.pressure_modes(state, R)[0]), 7 if delay is None else 8)
        if delay is not None:
            self.assertLess(phases["pressure_work_error"].max(), 2.e-12)
        assert_allclose((phases["mass"]/phases["density"]).sum(1),
                        wind.grid(state).volume, rtol=1.e-13)
        r = wind.residuals(state)
        for key in ("energy", "turbulent_energy", "internal_energy"):
            assert_allclose(r[key]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/state.photons.sum(), 0., atol=2.e-12)
        with TemporaryDirectory() as folder:
            name = Path(folder)/"wind.npz"
            wind.save(state, name)
            end = wind.resume(name)
            assert_array_equal(state.medium.log_open, end.medium.log_open)
            assert_array_equal(state.medium.J, end.medium.J)
