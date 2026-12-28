"""True halo columns and separate gas and sky luminosity budgets."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import Wind, columns, hydrogen, rays
from study.halo_observe import column_increase_bounds, covering_bounds, observe


class HaloObservation(unittest.TestCase):
    def setUp(self):
        self.edge = np.array([.3, 1., 2., 4.]) * 1.e18
        self.plasma = hydrogen()
        self.number = np.array([[.5, .5], [.001, 2.], [10., .1]])
        self.T = np.array([1.e4, 1.e6, 1.e5])
        self.sky = np.ones_like(self.plasma.photon) * 1.e8
        self.b = np.array([0., .3, 1.5, 4., 5.]) * 1.e18

    def sample(self, **kwargs):
        return observe(self.edge, self.number, self.T, self.number[:, 1],
                       self.plasma, self.sky, self.b, **kwargs)

    def test_chords(self):
        data = self.sample()
        wind = Wind(self.edge, self.edge[1], self.plasma)
        nH = self.number.sum(axis=1)
        state = wind.initial(nH, self.T, ions=self.number/nH[:, None])
        assert_allclose(data["column"], columns(wind, state, self.b))
        assert_allclose(data["column"][0], 2*np.diff(self.edge) @ self.number)
        assert_allclose(data["column"][-2:], 0.)
        # A uniform hollow shell is a ball minus the excised central ball.
        def half(radius):
            return np.sqrt(np.maximum(0., radius**2-self.b**2))
        length = 2*(half(self.edge[-1])-half(self.edge[0]))
        assert_allclose(data["length_cm"].sum(axis=1), length)
        assert_allclose(data["ion_Z"], [1, 1])
        assert_allclose(data["ion_charge"], [0, 1])

    def test_thermal_exchange_power(self):
        from rincewind.radhydro import plasma
        from rincewind.radiation.atoms import EV
        from test_cx_light import inputs

        net = plasma(inputs(), np.zeros((2, 5, 2)))
        n = np.array([[1., 0., 0., 0., .1]] * 3)
        data = observe(self.edge, n, self.T, 2*n[:, 4], net, 0., self.b)
        events = 1.e-9 * n[:, 0] * n[:, 4] * (4*np.pi/3) * np.diff(self.edge**3)
        # Of 31.5 eV radiated per capture, one 15 eV photon enters the rays.
        assert_allclose(data["intrinsic_bolometric_erg_s"], events*31.5*EV)
        assert_allclose(data["emitted_erg_s"][:, 0], events*15.*EV)
        assert_allclose(data["ungrouped_erg_s"], events*16.5*EV)
        absorbed = data["absorbed_gas_erg_s"].sum()
        self.assertGreater(absorbed, 0.)
        assert_allclose(data["net_bolometric_erg_s"] + absorbed, events.sum()*31.5*EV)

    def test_power_and_reciprocity(self):
        annuli = np.linspace(0., self.edge[-1], 10)
        data = self.sample(annuli=annuli)
        paths = rays.chords(self.edge, annuli)
        opacity = self.number @ self.plasma.sigma
        energy = self.plasma.photon
        emitted = data["emitted_erg_s"]
        escaping = data["escaping_erg_s"]
        absorbed = data["absorbed_gas_erg_s"]
        sky_loss = data["absorbed_background_erg_s"]
        # Isolate each emitting shell and compare its direct outgoing
        # power to the escape probability from the unit sky.
        for i in range(len(emitted)):
            source = np.zeros_like(emitted)
            source[i] = emitted[i]/energy
            light = rays.transport(paths, opacity, source, self.sky*0.)
            assert_allclose(escaping[i], light.escaped*energy, rtol=1.e-12)
        assert_allclose(emitted.sum(0), (absorbed+escaping).sum(0), rtol=1.e-12)
        assert_allclose(data["incident_erg_s"],
                        data["transmitted_erg_s"]+sky_loss.sum(0), rtol=1.e-12)
        self.assertLess(data["net_erg_s"].min(), 0.)
        assert_allclose(data["net_bolometric_erg_s"],
                        data["intrinsic_bolometric_erg_s"].sum()-absorbed.sum()-sky_loss.sum())

    def test_no_gas_light(self):
        data = self.sample(self_light=False)
        assert_allclose(data["escaping_erg_s"], data["emitted_erg_s"])
        assert_allclose(data["absorbed_gas_erg_s"], 0.)
        assert_allclose(data["flux_gas"], 0.)
        self.assertGreater(data["absorbed_background_erg_s"].sum(), 0.)
        self.sky *= 0.
        data = self.sample(self_light=False)
        assert_allclose(data["net_bolometric_erg_s"], data["intrinsic_bolometric_erg_s"].sum())

    def test_partial_covering(self):
        # With a hole only an annulus exceeds the threshold. Solve
        # 2*(sqrt(4-b^2)-sqrt(1-b^2)) = 3 at its inner boundary.
        inner2, outer2 = 1-.25**2, 4-1.5**2
        for disk in (.5, 1., 2., 3.):
            lo, hi = covering_bounds([1., 1.3, 2.], [1., 1.], 3., disk)
            exact = max(min(disk**2, outer2)-inner2, 0.) / disk**2
            self.assertLessEqual(lo, exact+1.e-14)
            self.assertGreaterEqual(hi, exact-1.e-14)
            self.assertLessEqual(hi-lo, 1.e-5)

    def test_projected_change(self):
        # A uniform sphere with an enhanced inner core. Doubling the
        # column requires 4*sqrt(.6² - b²) >= sqrt(1 - b²).
        edge = [0., .6, 1.]
        result = column_increase_bounds(edge, [1., 1.], [5., 1.], .1)
        area = (16*.6**2-1)/15
        for name, exact in (("area", area), ("outside", area-.1**2),
                            ("radius", np.sqrt(area))):
            low, high = result[name]
            self.assertLessEqual(low, exact)
            self.assertGreaterEqual(high, exact)
        self.assertLess(result["area"][1] - result["area"][0], 1.e-9 + 1.e-5*area)
        inverse = column_increase_bounds(edge, [5., 1.], [1., 1.], .1)
        assert_allclose(inverse["area"], 0., atol=1.e-9)
        with self.assertRaises(ValueError):
            column_increase_bounds(edge, [1.], [1., 1.], .1)

    def test_projected_annulus(self):
        # Both models have an empty cavity. One doubles the other
        # everywhere. Only an annulus reaches the absolute column cut.
        result = column_increase_bounds([1., 2.], [.5], [1.], 3., outside=0.)
        inner2, outer2 = 1-.25**2, 4-1.5**2
        low, high = result["area"]
        self.assertLessEqual(low, (outer2-inner2)/4.)
        self.assertGreaterEqual(high, (outer2-inner2)/4.)
        self.assertEqual(result["outside"], result["area"])

    def test_uniform_ball(self):
        # Unit radial optical depth. Integrate the transmission over
        # projected area, 2*integral_0^1 mu exp(-2*mu) dmu.
        net = hydrogen([14., 50.])
        radius = 1.e18
        number = [[1./(radius*net.sigma[0, 0]), 1.]]
        transmit = .5*(1.-3.*np.exp(-2.))
        escape = .75*(1.-transmit)
        q = observe([0., radius], number, [1.e5], [1.], net, [1.], [],
                    annuli=np.linspace(0., radius, 257))
        assert_allclose(q["transmitted_erg_s"]/q["incident_erg_s"], transmit, rtol=1.e-4)
        assert_allclose(q["escaping_erg_s"]/q["emitted_erg_s"], escape, rtol=1.e-4)
