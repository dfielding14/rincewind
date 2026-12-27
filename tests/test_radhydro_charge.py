"""Atomic accounting for a low-density, evolving radiating plasma."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import Wind, charge, hydrogen, plasma, solar_cooling
from rincewind.radiation.atoms import EV, K_B


def inputs():
    """H and He, with one photon group above both He thresholds."""
    return dict(Z=[1, 2], abundance=[1., .1], atomic_weight=[1., 4.],
                logT=[3., 7.], energy=[100.], threshold=[13.6, 0., 24.6, 54.4, 0.],
                impact=np.zeros((2, 5)), recombination=np.zeros((2, 5)),
                sigma=np.zeros((5, 1)), sigma2=np.zeros((5, 1)))


class Charges(unittest.TestCase):
    def test_reactions_preserve_gas_phase_share_after_depletion(self):
        rates = inputs()
        rates["impact"][:, 2] = 1.
        net = jax.device_put(plasma(rates, np.zeros((2, 5, 2))))
        assert_allclose(net.atomic_weight, [1., 4.])
        x = np.array([[1., 0., .4, 0., 0.], [1., 0., 0., 0., 0.]])
        at = charge.interval(net.logT, np.full(2, 1.e4))
        photo = charge.photo(net, np.zeros((2, 1)))
        new = charge.advance(net, x, np.ones(2), at, photo, 1., depleted=True)
        assert_allclose(new[0], [1., 0., .2, .2, 0.])
        assert_allclose(new[1], x[1])

    def test_neutrals_cool_without_electrons(self):
        rates = inputs()
        # Two escaping lines, one excited by H and one by He.
        rates["cool_H0"] = np.zeros((2, 5))
        rates["cool_He0"] = np.zeros((2, 5))
        rates["cool_H0"][:, 2] = 1.e-23
        rates["cool_He0"][:, 0] = 2.e-23
        net = plasma(rates, np.zeros((2, 5, 2)))
        x = [1., 0., 1., 0., 0.]
        edges = np.linspace(0., 1.e18, 5)
        for mode in ("nei", "cie"):
            w = Wind(edges, edges[1], net, mode=mode)
            s = w.advance(w.initial(10., 1.e4, ions=x), 1.e9)
            loss = 10.*1.*3.e-23*1.e9*(4*np.pi/3)*edges[-1]**3
            assert_allclose(s.energy[0], loss, rtol=1.e-11)
            assert_allclose(s.photons, 0., atol=0.)
            self.assertLess(w.profile(s)["temperature"].max(), 1.e4)
            self.assertLess(abs(w.residuals(s)["energy"])/loss, 1.e-11)

    def test_against_dense_matrix(self):
        rng = np.random.default_rng(139)
        n = 17
        up, down, jump = rng.exponential(size=(3, 6, n))
        up[:, -1] = down[:, 0] = 0.
        jump[:, -2:] = 0.
        x = rng.dirichlet(np.ones(n), 6)
        for dt in [.15, 50., 1.e50]:
            y = np.asarray(charge.solve(x, up, down, jump, dt))
            self.assertTrue(np.all(y >= 0.))
            assert_allclose(y.sum(axis=1), 1., rtol=5.e-14)
            for i, (a, b, c) in enumerate(zip(up, down, jump)):
                matrix = (np.diag(a+b+c) - np.diag(a[:-1], -1)
                          - np.diag(b[1:], 1) - np.diag(c[:-2], -2))
                if dt > 1.e40:
                    assert_allclose(matrix @ y[i], 0., atol=5.e-14)
                else:
                    expected = np.linalg.solve(np.eye(n)+dt*matrix, x[i])
                    assert_allclose(y[i], expected, rtol=1.e-12)

    def test_auger_counts_one_photon_two_electrons(self):
        a = inputs()
        a["sigma2"][2] = 2.e-18
        net = plasma(a, np.zeros((2, 5, 2)))
        light = charge.photo(net, np.array([[1.e18]]))
        x = charge.advance(net, np.array([[1., 0., 1., 0., 0.]]), np.ones(1),
                           (np.array([0]), np.array([0.])), light, .5)
        assert_allclose(x, [[1., 0., .5, 0., .5]])
        assert_allclose(x @ net.electrons, .1*net.nuclei[0])
        assert_allclose(x @ net.binding, .05*79*EV*net.nuclei[0])

    def test_charge_neutral_hydrogen(self):
        net = jax.device_put(hydrogen())
        T = np.geomspace(1.e4, 1.e7, 40)
        n = np.ones_like(T)
        x = charge.equilibrium(net, T, n, np.zeros((len(T), len(net.photon))))
        at = charge.interval(net.logT, T)
        ion = charge.linear(net.impact, at)[:, 0]
        rec = charge.linear(net.alpha, at)[:, 1]
        assert_allclose(x[:, 1], ion/(ion+rec), rtol=1.e-11)
        pressure = (1+x[:, 1])*n*K_B*T
        zero = np.zeros_like(x)
        y, error = charge.at_pressure(net, n/net.weight[0], pressure, x[:, ::-1], (zero, zero))
        self.assertLess(float(error), 1.e-8)
        assert_allclose(x, y, atol=1.e-8)

    def test_electron_transfer_uses_both_partners(self):
        a = inputs()
        # He+ + H -> He + H+ releases 11 eV. Of this, 6 eV heats gas.
        a["cx_ion"] = np.zeros((2, 5, 2))
        a["cx_rec"] = np.zeros((2, 5, 2))
        a["cx_rec"][:, 3, 0] = 1.e-9
        a["cx_heat_rec"] = np.full((5, 2), 6.)
        net = plasma(a, np.zeros((2, 5, 2)))
        wind = Wind([0., 1.e19, 2.e19], 1.e19, net, field_tol=1.e-11)
        start = wind.initial(10., 2.e4, ions=[1, 0, 0, 1, 0])
        end = wind.advance(start, 1.e7)
        events = float(end.ions[:, 2].sum()*net.weight[2])
        self.assertGreater(events, 0.)
        assert_allclose(end.ions[:, 1].sum()*net.weight[1], events, rtol=1.e-9)
        assert_allclose(end.energy[0], 5*EV*events, rtol=1.e-9)
        assert_allclose(end.U[:, 2].sum()-start.U[:, 2].sum(), 6*EV*events, rtol=1.e-9)

    def test_solar_curve_units_and_range(self):
        T, coefficient = solar_cooling()
        assert_allclose([T[0], T[-1]], [1.e4, 1.e8])
        self.assertTrue(np.all(np.diff(T) > 0.))
        peak = coefficient.argmax()
        assert_allclose(T[peak], 232700.)
        assert_allclose(coefficient[peak], 5.4322e-22, rtol=1.e-5, atol=0.)

    def test_matched_cloudy_losses(self):
        temperature, coefficient = solar_cooling("cloudy")
        gnat, _ = solar_cooling()
        assert_allclose(temperature[:len(gnat)], gnat)
        assert_allclose(temperature[-1], 1.e9)
        self.assertTrue(np.all(np.diff(temperature) > 0.))
        self.assertTrue(np.all(coefficient > 0.))
        peak = coefficient.argmax()
        assert_allclose(temperature[peak], 243700.)
        assert_allclose(coefficient[peak], 5.262604e-22, rtol=1.e-6, atol=0.)
        with self.assertRaises(ValueError):
            solar_cooling("unknown")

    def test_impossible_tables(self):
        a = inputs()
        emission = np.zeros((2, 5, 2))
        a["impact"][0, 1] = 1.
        with self.assertRaisesRegex(ValueError, "boundary"):
            plasma(a, emission)
        a["impact"][0, 1] = 0.
        a["sigma2"][2] = 1.e-18
        a["energy"] = [60.]
        with self.assertRaisesRegex(ValueError, "threshold"):
            plasma(a, emission)
        a["energy"] = [100.]
        emission[0, 2, 0] = 1.e-22
        with self.assertRaisesRegex(ValueError, "bolometric"):
            plasma(a, emission)

    def test_captures_must_emit_the_binding_energy(self):
        a = inputs()
        a["recombination"][:, 1] = 1.e-12
        with self.assertRaisesRegex(ValueError, "binding"):
            plasma(a, np.zeros((2, 5, 2)))
        a["logT"] = [1.e4, 1.e6]
        with self.assertRaisesRegex(ValueError, "logarithm"):
            plasma(a, np.zeros((2, 5, 2)))

    def test_electron_count_in_nearly_neutral_gas(self):
        a = inputs()
        a["recombination"][:, 1] = 1.e-12
        power = np.zeros((2, 5, 2))
        power[:, 1, -1] = 1.e-12*13.6*EV
        net = jax.device_put(plasma(a, power))
        x = np.array([[1., 0., 1., 0., 0.]])
        light = (np.array([[1.e-32, 0., 0., 0., 0.]]), np.zeros_like(x))
        rho, p = np.ones(1)/net.weight[0], np.array([1.1*K_B*1.e4])
        y, error = charge.at_pressure(net, rho, p, x, light)
        self.assertLess(float(error), 1.e-8)
        # Photoionization balances alpha*n_H*x_e² at small x_e.
        assert_allclose(y[0, 1], 1.e-10, rtol=2.e-8, atol=0.)

    def test_fast_exchange_cannot_hide_electron_imbalance(self):
        a = inputs()
        cH, cHe, rate = 1.e-16, 1.e-22, 1.e-12
        a["impact"][:, [0, 2]] = cH, cHe
        a["recombination"][:, [1, 3, 4]] = rate-cH, rate-cHe, rate
        for key, ion in [("cx_ion", 2), ("cx_rec", 3)]:
            a[key] = np.zeros((2, 5, 2))
            a[key][:, ion, 0] = 1.e-10
        light = np.zeros((2, 5, 2))
        light[:, :, -1] = a["recombination"]*np.roll(a["threshold"], 1)*EV
        net = plasma(a, light)
        w = Wind([0., 1.e19, 2.e19], 1.e19, net, mode="pie", self_light=False)
        q = w.profile(w.advance(w.initial(1., 8000.), 1.e6, limit=3))
        # He + H+ <-> He+ + H cancels in the free electron equation.
        expected = (cH + .1*cHe)/rate
        assert_allclose(q["ne"]/q["nH"], expected, rtol=2.e-6)

    def test_spectrum_uses_each_shells_ions_and_temperature(self):
        net = hydrogen()
        T = np.geomspace(2.e3, 5.e6, 17)
        pairs = np.random.default_rng(7).exponential(size=(len(T), 2))
        at = charge.interval(net.logT, T)
        found = charge.spectrum(net, at, pairs)
        expected = np.zeros_like(found)
        for ion in range(2):
            for group in range(len(net.photon)):
                coefficient = np.interp(np.log10(T), net.logT, net.bands[:, ion, group])
                expected[:, group] += coefficient*pairs[:, ion]
        assert_allclose(found, expected, rtol=5.e-12, atol=1.e-35)
