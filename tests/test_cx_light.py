"""Prompt charge exchange light uses one event and one energy debit."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import Medium, Wind, exchange, intensity, parcel, plasma
from rincewind.radiation.atoms import EV


def inputs():
    """He²⁺ captures from H. Of 40.8 eV released, 9.3 heats and 15 enters rays."""
    a = dict(Z=[1, 2], abundance=[1., .1], atomic_weight=[1., 4.],
             logT=[3., 7.], energy=[15.], threshold=[13.6, 0., 24.6, 54.4, 0.],
             impact=np.zeros((2, 5)), recombination=np.zeros((2, 5)),
             sigma=np.zeros((5, 1)), cx_ion=np.zeros((2, 5, 2)),
             cx_rec=np.zeros((2, 5, 2)), cx_heat_rec=np.zeros((5, 2)),
             cx_emission_rec=np.zeros((5, 2, 1)))
    a["sigma"][0] = 1.e-20
    a["cx_rec"][:, 4, 0] = 1.e-9
    a["cx_heat_rec"][4, 0] = 9.3
    a["cx_emission_rec"][4, 0, 0] = 15.*EV
    return a


class CaptureLight(unittest.TestCase):
    def test_counts_heat_and_absorption(self):
        net = plasma(inputs(), np.zeros((2, 5, 2)))
        for medium in (None, Medium(implicit=True)):
            w = Wind([0., 1.e19, 2.e19], 1.e19, net, medium=medium, field_tol=1.e-11)
            s = w.initial(10., 2.e4, ions=[1, 0, 0, 0, 1])
            end = w.advance(s, 1.e6)
            events = float(end.ions[:, 3].sum()*net.weight[3])
            emitted, absorbed, escaped = np.asarray(end.photons)[1:, 0]
            self.assertGreater(absorbed, 0.)
            self.assertGreater(escaped, 0.)
            assert_allclose([emitted, absorbed+escaped], events, rtol=1.e-9)
            assert_allclose(end.ions[:, 1].sum()*net.weight[1], events+absorbed, rtol=1.e-9)
            assert_allclose(end.energy[:2], EV*np.array([31.5*events, 15.*absorbed]), rtol=1.e-9)
            delta = end.U[:, 2].sum()-s.U[:, 2].sum()
            assert_allclose(delta, EV*(9.3*events+1.4*absorbed), rtol=1.e-9)

    def test_fast_exchange_of_trace_ions(self):
        a = inputs()
        a["sigma"] *= 0.
        net = plasma(a, np.zeros((2, 5, 2)))
        # The limiting reagent can be rarer than the absolute tolerance
        # on an ion fraction and almost completely consumed in one step.
        for model in (None, Medium(implicit=True)):
            w = Wind([0., 1.e19, 2.e19], 1.e19, net, medium=model)
            for h, he in ((1., 1.e-10), (1.e-10, 1.)):
                s = w.initial(10., 3.e4, ions=[h, 1.-h, 1.-he, 0., he])
                end = w.advance(s, 1.e10)
                helium = end.ions[:, 3].sum()*net.weight[3]
                # Count the change in the smaller H population.
                j = 1 if h == 1. else 0
                donors = abs((end.ions[:, j]-s.ions[:, j]).sum())*net.weight[j]
                assert_allclose([donors, end.photons[1, 0]], helium, rtol=2.e-6)
                assert_allclose(end.energy[0], helium*31.5*EV, rtol=2.e-6)
                if model is None:
                    # In this transparent gas both partner counts converge
                    # at fixed incident light before the first ray sweep.
                    self.assertEqual(int(end.sweeps), 1)

    def test_small_exchange_counts(self):
        x = np.array([[1.e-26], [1.]])
        z = np.array([[0.], [.99]])
        # Ignore negligible absolute discrepancies. A rapid balanced
        # cycle may process the same nucleus many times in one step.
        error = exchange.count_error(x, x, z, np.array([[100.], [1.e8]]), 1.)
        assert_allclose(error, [1.e-10, .01])

    def test_diagnostics_include_light_without_feedback(self):
        net = plasma(inputs(), np.zeros((2, 5, 2)))
        w = Wind([0., 1.e19, 2.e19], 1.e19, net, self_light=False)
        s = w.initial(10., 2.e4, ions=[1, 0, 0, 0, 1])
        # Uniform gas emits 10^-8 photons/cm³/s and has a diameter depth of four.
        expected = 1.e-8*(-np.expm1(-4.))/(4.*np.pi*1.e-19)
        assert_allclose(intensity(w, s, [0.])["wind"], expected)
        q = w.profile(s)
        history = dict(time=[0., 2.], density=q["density"], temperature=q["temperature"],
                       ions=q["fractions"])
        light = parcel.spectrum(net, history, by_ion=True)
        assert_allclose(light[:4], 0.)
        assert_allclose(light[4], 2.e-8/q["density"][0])

    def test_check_event_energy(self):
        a = inputs()
        for value in (-1., np.nan, 32.):
            a["cx_emission_rec"][4, 0, 0] = EV*value
            with self.assertRaisesRegex(ValueError, "cx_emission_rec"):
                plasma(a, np.zeros((2, 5, 2)))

    def test_upward_transfer_counts_ionized_helium(self):
        # X becomes more ionized when He⁺ takes its electron. Interpolate rates.
        rate = np.zeros((2, 9, 2))
        rate[:, 5, 1] = [1., 3.]
        power = np.zeros((9, 2, 1))
        power[5, 1, 0] = 15.*EV
        charge = np.array([0, 1, 0, 1, 2, 0, 1, 2, 3])
        threshold = np.array([13.6, 0., 24.6, 54.4, 0., 5.39, 75., 122., 0.])
        data = dict(logT=[3., 7.], Z=[1, 2, 3], energy=[15.], cx_ion=rate, cx_rec=rate*0.,
                    cx_heat_ion=np.zeros((9, 2)), cx_emission_ion=power)
        pair = exchange.from_tables(data, charge, threshold == 0., threshold)
        number = np.arange(9.)[None, :]
        at = np.array([0]), np.array([.5])
        [(ion, events, photons)] = exchange.channels(pair, number, at)
        assert_allclose(ion, [5])
        assert_allclose(events @ photons, 5.*3.*2.)
