"""Check the direct level balance and the travel time of a cooling parcel."""

from types import SimpleNamespace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds
from rincewind.radhydro import Medium, Wind, capture, charge, cii, fine, line_cooling, parcel, plasma
from rincewind.radiation.atoms import K_B
from test_radhydro_fine import example


def atom():
    """Three levels of C I with half the gas-phase carbon in C II."""
    rates, power, levels = example()
    rates["impact"] = rates["impact"].copy()
    rates["impact"][:, 5] = rates["recombination"][:, 6] = 1.e-12
    power[:, 5] = power[:, 6]
    rates["cool_H0"][:, 5] = rates["cool_H0"][:, 6]
    rates["cool_He0"] = .4*rates["cool_H0"]
    levels["reference"][:, 0, 2] = .4*levels["reference"][:, 0, 1]
    levels.update(index=[5], A=[[1.e-7, 1.e-9, 3.e-7]], dE=[[1.e-14, 3.e-14, 2.e-14]],
                  g=[[3., 5., 5./3.]])
    levels["k"][:, 0, :, :] = [[2.e-7, 8.e-10, 3.e-10], [1.e-7, 3.e-10, 4.e-10],
                                [4.e-7, 6.e-10, 2.e-10]]
    return plasma(rates, power, fine_structure=levels)


class CoolingLines(unittest.TestCase):
    def test_pressure_envelope_can_peak_at_intermediate_density(self):
        # A single line with coefficient n/(1+n²) peaks at n=1.
        coeff = np.zeros((10, 1, 1))
        coeff[[2, 7]] = 1.
        line = line_cooling.Lines(1., np.array([0]), coeff)
        pressure = np.array([.5, 1., 10.])
        y = np.ones((3, 1))
        upper = line_cooling.emission(line, pressure, y, y, ceiling=True)
        assert_allclose(upper[:, 0], [.4, .5, .5])

    def test_two_level_cooling_time(self):
        rates, power, levels = example()
        rates["impact"] = rates["impact"].copy()
        rates["impact"][:, 5] = 1.e-8      # hold all carbon in C+
        rates["cool_He0"] = .3*rates["cool_H0"]
        for key in ("k", "reference"):
            levels[key][..., 2] = .3*levels[key][..., 1]
        net = plasma(rates, power, fine_structure=levels)
        Pk = np.array([1.e4, 1.e6, 1.e8])
        x = np.zeros((len(Pk), 12))
        x[:, [0, 2, 6]] = 1.
        scale = K_B*(x[0] @ (net.weight+net.electrons))
        law = MixingParcel(partial_cooling=True, deterministic=True)
        model = Clouds(0., 0., 1.e29, 80.*scale, law=law)
        s = SimpleNamespace(passive_hot=x, passive_cold=x, pressure=Pk*K_B,
                            rho=Pk*K_B/(720.*scale), temperature=80.*scale,
                            temperature_ratio=np.full_like(Pk, 9.), radius=1.e15,
                            slip=1.e5, sigma=0., present=Pk > 0., active=Pk > 0.)

        def travel(lines):
            wind = Wind([0., 1.e18, 2.e18], 1.e18, net,
                        medium=Medium(clouds=model, capture_lines=lines))
            result = capture.fields(wind.inputs, wind.options, s)
            time = 1./result["inv_capture"]
            p = np.exp(-law.escape_rate(s, model)*time)
            self.assertTrue(np.all((p <= result["release"]) & (result["release"] <= 1.)))
            return time

        # Equal area factors mix 3 parts cold with 1 part hot to give 240 K.
        # Compare against direct isobaric integration per carbon ion.
        def seconds_per_kelvin(T, pressure):
            nH = pressure/(1.1004*T)
            down = nH*(8.e-10*(1.+.1*.3) + 2.e-4*2.e-7)
            return 2.5*K_B*1.1004/(2.e-4*cii.emission(T, down).power)

        dilute, finite = travel(False), travel(True)
        assert_allclose(dilute*Pk, dilute[0]*Pk[0], rtol=1.e-13)
        expected = [quad(seconds_per_kelvin, 80., 240., args=P)[0] for P in Pk]
        assert_allclose(finite, expected, rtol=1.e-4)
        self.assertGreater(finite[-1], 100.*dilute[-1])
        history = parcel.follow(net, Pk[1]*K_B, (240., x[1]),
                                target=80., limit=2.*expected[1], tol=1.e-9)
        self.assertTrue(history["hit"])
        assert_allclose(history["time"][-1], expected[1], rtol=1.e-7)

    def test_reference_subtraction_and_level_balance(self):
        net = atom()
        grid = capture.table(net)
        rest, lines = line_cooling.prepare(net, grid)
        # Include a tapered interval, uncorrected hot knots and depleted C.
        abundance = np.array([[1., 1., .2], [1., 1., 1.], [.98, .98, 4.], [1., 1., 0.]])
        theta = abundance @ grid.theta.T
        electrons = abundance @ grid.electrons.T
        P = K_B*np.array([1., 1.e10, 1.e4, 1.e5])
        new = jax.jit(line_cooling.emission)(lines, P, theta, electrons, abundance)
        def loss(g):
            return (abundance @ g.power.T)*electrons + abundance[:, :1]*(abundance @ g.neutral.T)
        at = charge.interval(net.logT, 10.**grid.logT)
        ions = net.weight*np.array([1., 0., 1., 0., 0., .5, .5, 0., 0., 0., 0., 0.])
        for i, metals in enumerate(abundance):
            rho = P[i]/theta[i]
            number = rho[:, None]*ions*metals[net.element]
            T, row, colliders, taper = fine.conditions(net, at, number, rho*electrons[i])
            emitted, ref = fine.radiation(net.fine_structure, T, row, colliders)
            scale = taper*number[:, 5]/rho**2
            assert_allclose(new[i], scale*emitted.sum((1, 2)), rtol=1.e-12)
            assert_allclose(loss(rest)[i]+scale*ref[:, 0], loss(grid)[i], rtol=1.e-12)
        assert_allclose(new[-1], 0.)
        self.assertTrue(np.all(lines.coefficients >= 0.))
        self.assertTrue(np.all(rest.neutral >= 0.))
        self.assertTrue(np.all(rest.power >= 0.))

    def test_invalid_reference(self):
        net = atom()
        grid = capture.table(net)
        with self.assertRaisesRegex(ValueError, "fine_structure"):
            line_cooling.prepare(net._replace(fine_structure=None), grid)
        with self.assertRaisesRegex(ValueError, "reference"):
            line_cooling.prepare(net, grid._replace(power=grid.power*0.))
        with self.assertRaisesRegex(ValueError, "capture_lines"):
            Medium(capture_lines=True)
        with self.assertRaisesRegex(ValueError, "per-ion"):
            capture.table(net, curve=(net.logT, net.logT), lines=True)
