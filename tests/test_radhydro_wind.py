"""End-to-end tests of the spherical gas, light and ion inventories."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import AdvanceError, Wind, columns, gas, hydrogen, intensity, plasma
from rincewind.radiation.atoms import EV, K_B


def absorber(energy=13.6):
    """Pure hydrogen with photoionization alone, to isolate the energy cost."""
    rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[2., 8.],
                 energy=[energy], threshold=[13.6, 0.], sigma=[[1.e-18], [0.]],
                 impact=np.zeros((2, 2)), recombination=np.zeros((2, 2)))
    return plasma(rates, np.zeros((2, 2, 2)))


RADII = np.linspace(0., 3.e18, 7)


class RadiationHydrodynamics(unittest.TestCase):
    def check_budget(self, wind, state):
        residual = wind.residuals(state)
        scale = np.asarray(state.initial + state.source)
        self.assertLess(abs(residual["mass"])/scale[0], 5.e-12)
        self.assertLess(abs(residual["wind"])/scale[0], 5.e-12)
        self.assertLess(abs(residual["momentum"])/np.sqrt(scale[0]*scale[2]), 5.e-12)
        self.assertLess(abs(residual["energy"])/(scale[2]+scale[4]), 5.e-12)
        light = state.photons.sum(axis=0)+1.
        assert_allclose(residual["photons"]/light, 0., atol=5.e-12)

    def test_photons_at_the_edge_do_not_heat(self):
        wind = Wind(RADII, 1.e18, absorber(), photons=1.e48, field_tol=1.e-10)
        s = wind.advance(wind.initial(10., 1.e4, ions=[1., 0.]), 1.e8)
        q = wind.profile(s)
        self.assertGreater(q["fractions"][0, 1], .9)
        # Ionization increases the number of particles, lowering T even
        # at fixed pressure. Radiation momentum drives a small flow.
        assert_allclose(q["pressure"], 10.*1.e4*K_B, rtol=2.e-6)
        self.assertLess(q["temperature"][0], .53e4)
        self.assertGreater(float(s.energy[2]), 0.)
        self.check_budget(wind, s)

    def test_excess_energy_heats_and_accelerates(self):
        wind = Wind(RADII, 1.e18, absorber(30.), photons=1.e48, field_tol=1.e-10)
        start = wind.initial(10., 1.e4, ions=[1., 0.])
        s = wind.advance(start, 1.e8)
        heat = s.U[:, 2].sum()-start.U[:, 2].sum()+s.out[2]
        assert_allclose(heat, 16.4*EV*s.photons[2, 0], rtol=5.e-8)
        q = wind.profile(s)
        self.assertGreater(q["temperature"][0], 5.e4)
        self.assertGreater(q["velocity"].max(), 0.)
        self.check_budget(wind, s)

    def test_short_pulse_is_resolved_and_restartable(self):
        # The gas crossing time exceeds the entire pulse.
        def setup(stars):
            return Wind(RADII, 1.e18, absorber(20.), age=[0., 1.e7, 2.e7],
                        photons=[[0.], [stars], [0.]], light_travel=True, max_step=1.e7)

        wind = setup(1.e46)
        before = wind.advance(wind.initial(1., 1.e4), 2.e7)
        assert_allclose(before.photons[0], 1.e53)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wind.npz"
            wind.save(before, path)
            recovered = wind.resume(path)
            with self.assertRaisesRegex(ValueError, "setup"):
                setup(1.e47).resume(path)
        direct = wind.advance(before, 3.e8)
        resumed = wind.advance(recovered, 3.e8)
        for a, b in zip(jax.tree_util.tree_leaves(direct), jax.tree_util.tree_leaves(resumed)):
            assert_array_equal(a, b)
        self.assertGreater(float(direct.photons[2, 0]), float(before.photons[2, 0]))
        self.check_budget(wind, direct)

    def test_passive_screen_absorption_is_separate(self):
        wind = Wind(RADII, 1.e18, absorber(20.), photons=1.e44,
                    screen=np.full((6, 1), 1.e-16))
        start = wind.initial(1., 1.e4, ions=[1., 0.])
        end = wind.advance(start, 1.e7)
        self.assertGreater(float(end.shielded[0]), .98*1.e51)
        assert_allclose(end.energy[1], 20*EV*end.photons[2, 0], rtol=1.e-13)
        self.check_budget(wind, end)

    def test_background_and_distributed_light_on_pencil_beams(self):
        R = RADII[-1]
        photons = 1.e45
        wind = Wind(RADII, R, absorber(20.), photons=photons, background=.1)
        state = wind.initial(.3, 1.e4, ions=[1., 0.])
        b = np.array([0., .5*R, R, 2*R])
        chord = 2*np.sqrt(np.maximum(0., R**2-b**2))
        k = .3e-18
        assert_allclose(columns(wind, state, b)[:, 0], .3*chord)
        measured = intensity(wind, state, b)
        assert_allclose(measured["wind"], 0.)
        assert_allclose(measured["background"][:, 0], .1*np.exp(-k*chord))
        source = photons/(4*np.pi*wind.inputs.grid.volume.sum())
        assert_allclose(measured["stars"][:, 0], source*(-np.expm1(-k*chord))/k)

    def test_curve_units(self):
        wind = Wind(RADII, 1.e18, hydrogen(), mode="cie",
                    cie_curve=([1.e4, 1.e7], [2.e-22, 2.e-22]))
        rho, stop = 4., 1.e9
        s = wind.advance(wind.initial(rho, 1.e6), stop)
        expected = 4*np.pi/3*RADII[-1]**3 * rho**2 * 2.e-22 * stop
        assert_allclose(s.energy[0], expected, rtol=1.e-12)
        assert_allclose(s.photons, 0.)
        self.assertLess(wind.profile(s)["temperature"].max(), 1.e6)
        self.check_budget(wind, s)

    def test_wind_photons_ionize_outer_gas(self):
        net = hydrogen([14., 17., 30., 60.])
        results = []
        for on in [False, True]:
            wind = Wind(RADII, 1.e18, net, self_light=on)
            initial = wind.initial(10., [1.e6, 1.e6, 8.e3, 8.e3, 8.e3, 8.e3])
            s = wind.advance(initial, 1.e8)
            q = wind.profile(s)
            self.check_budget(wind, s)
            self.assertEqual(np.any(q["flux"] > 0.), on)
            results.append(q["fractions"][3, 1])
        self.assertGreater(results[1], results[0])

    def test_injection_separates_momentum_and_kinetic_power(self):
        for moving in (False, True):
            wind = Wind(RADII, 1.e18, absorber(), mass=1.e20, power=1.e34,
                        injected=[0., 1.], comoving=moving)
            v = 5.e6
            start = wind.initial(1., 1.e6, v, ions=[1., 0.])
            s = wind.advance(start, 1.e5)
            assert_allclose(s.source[0], 1.e25)
            self.assertGreater(float(s.source[4]), 0.)
            if moving:
                assert_allclose(s.boost, 1.e25*np.array([v, .5*v**2]), rtol=1.e-4)
            else:
                assert_array_equal(s.boost, [0., 0.])
            self.check_budget(wind, s)

    def test_cold_supersonic_gravity_matches_energy_flux(self):
        edges = RADII + 1.e18
        wind = Wind(edges, 2.e18, absorber(), potential=lambda r: 1.e13*np.log(r/1.e18))
        grid = wind.inputs.grid
        v = 1.e8
        state = wind.initial(1., 100., v, ions=[1., 0.])
        flux, source = gas.fluxes(grid, state.U)
        pressure = wind.profile(state)["pressure"]
        gravity = source - pressure*np.diff(grid.area)
        work = (flux[:-1, 0]*(grid.face_phi[:-1]-grid.phi)
                - flux[1:, 0]*(grid.face_phi[1:]-grid.phi))
        assert_allclose(v*gravity[1:-1], work[1:-1], rtol=1.e-8)

    def test_invalid_options(self):
        for options in [dict(mode="cie", photons=1.), dict(age=[1., 1.]),
                        dict(mode="pie", light_travel=True), dict(max_step=0.),
                        dict(mode="nei", cie_curve=([1., 2.], [1., 1.])),
                        dict(injected=[1., .2])]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                Wind(RADII, 1.e18, absorber(), **options)

    def test_photoionization_equilibrium_is_instantaneous(self):
        # With photoionization and no recombination the equilibrium
        # gas is fully ionized, even with a tiny photon supply.
        for mode in ("pie", "nei"):
            wind = Wind(RADII, 1.e18, absorber(), mode=mode, annuli=8, photons=1.e36)
            state = wind.initial(1., 1.e4, ions=[1., 0.])
            final = wind.advance(state, 1.e6)
            ionized = wind.profile(final)["fractions"][:, 1]
            if mode == "pie":
                assert_allclose(ionized, 1.)
                self.assertGreater(float(final.energy[4]), 0.)
            else:
                self.assertLess(ionized.max(), 1.e-10)
                self.assertEqual(float(final.energy[4]), 0.)
            self.check_budget(wind, final)

    def test_recover_last_accepted_step(self):
        wind = Wind(RADII, 1.e18, absorber(), max_step=1.e4)
        start = wind.initial(1., 8000.)
        with self.assertRaisesRegex(AdvanceError, "Step limit") as context:
            wind.advance(start, 4.e4, limit=2)
        midway = context.exception.state
        self.assertEqual(float(midway.time), 2.e4)
        continued = wind.advance(midway, 4.e4)
        whole = wind.advance(start, 4.e4)
        assert_array_equal(continued.U, whole.U)

    def test_stretching_length_and_time_preserves_ionic_columns(self):
        # At fixed temperature, n -> n/a and r -> a*r preserve optical
        # depths. Binary reaction times and flow times both grow by a.
        net = hydrogen()

        def stretch(a):
            w = Wind(a*RADII, a*1.e18, net, mass=a*4.e19, power=a*2.e33,
                     photons=a*1.e41, background=5.e3/a, light_travel=True)
            initial = w.initial(2./a, 1.e4, ions=[.3, .7])
            s = w.advance(initial, a*1.e10)
            self.check_budget(w, s)
            q = w.profile(s)
            return (q["temperature"], a*q["pressure"], q["velocity"],
                    columns(w, s, a*np.array([0., 1.e18])))

        for original, larger in zip(stretch(1.), stretch(1.7)):
            assert_allclose(larger, original, rtol=1.e-8)
