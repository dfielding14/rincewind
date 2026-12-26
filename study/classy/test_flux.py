"""Independent pencil-ray and thin-cloud limits of the CLASSY flux operator."""

import unittest

import numpy as np
from scipy import constants

from rincewind.absorption import SI_II_1526, Transition, absorption
from rincewind.observables import Units

from .steady import HERE, KEYS, Wind, load_hosts
from .flux import Flux, RelativeFlux


@unittest.skipUnless(
    (HERE / "references/cooling.npz").exists(), "Run study/classy/references/cooling.py first"
)
class FluxReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wind = Wind(load_hosts()["J1416+1223"])
        cls.x = np.array([-1.1, -0.95, 4.6, 100.0, -2.7, -0.7])
        t = cls.wind.radial(cls.x[:4])
        cls.t = {k: v[t["dnh"] > 0.0] for k, v in t.items()}
        ne = cls.t["nh_c"] / (2 * 0.75 * 0.62)
        cls.ratio = 1.919 * ne / (1650.0 + ne)
        cls.abundance = 3.24e-5 * 10.0 ** cls.x[5] * cls.t["zc"] / (1.0 + cls.ratio)

    def test_rincewind_pencil_ray(self):
        # One synthetic shell per quadrature weight. The same column, cloud
        # mass, intrinsic density and speed suffice on a central sightline.
        t, alpha = self.t, 10.0 ** self.x[4]
        units = Units(1.0, 1.0, 1.0)
        edges = np.linspace(1.0, 2.0, 1 + len(t["dnh"]))
        volume = 4 * np.pi / 3 * np.diff(edges**3)
        tc = constants.k * 1.0e4 / (0.62 * constants.m_p * 1.0e6)
        rho = (1.0e3 * constants.m_p / 0.75) * units.length_cm**3 / units.mass_g
        m = rho * t["dnh"] * volume / (np.diff(edges) * units.length_cm)
        count = m / (alpha**3 * t["mass"])
        q = np.column_stack((rho * t["nh_h"], t["v"], tc * rho * t["nh_c"], m * 0.0))
        c = np.column_stack((m, m * t["u"], m * (2.5 * tc + 0.5 * t["u"] ** 2), m * 0.0, count))
        run = dict(q=q[None], cold_U=c[None], edges=edges[None], cloud_temperature=tc)
        b, line = 20.0, SI_II_1526
        thermal2 = 2 * constants.k * 1.0e4 / (line.atomic_mass * constants.atomic_mass * 1.0e6)
        v = np.arange(-900.0, -150.0, 40.0)
        spec = absorption(
            run,
            np.r_[v - 20.0, v[-1] + 20.0],
            units=units,
            line=line,
            ion_per_h=self.abundance,
            b_turb_kms=np.sqrt(b * b - thermal2),
            sigma_cl_kms=self.x[3],
            sigma_inst_kms=20.0,
            samples_per_b=32,
        )
        model = Flux(self.wind, v, np.full(v.size, 1526), b=b, sigma_inst=20.0)
        np.testing.assert_allclose(spec["mean_hits"], t["hits"].sum() / alpha, rtol=5.0e-8)
        np.testing.assert_allclose(model.predict(self.x)[0], spec["flux"], atol=2.0e-5)

    def test_thin_cloud_blends_and_red_reference(self):
        # As the hit count increases at fixed integrated column, each chord
        # becomes optically thin. The exponent becomes a sum of Gaussian
        # column profiles. Integrate the transmitted flux directly.
        x = self.x.copy()
        x[4] = -7.0
        b = 20.0
        nodes, weights = np.polynomial.legendre.leggauss(32)
        lines = (
            (1193.29, 0.575, 1.0),
            (1190.42, 0.277, 1.0),
            (1194.50, 0.737, self.ratio),
            (1197.39, 0.150, self.ratio),
        )

        def transmission(center, width):
            v = center + 0.5 * width * nodes[:, None]
            tau = np.zeros(len(nodes))
            for wave, f, level in lines:
                scale = wave / 1193.29
                mean = constants.c / 1000.0 * (scale - 1.0) - scale * self.t["u"]
                # A common cloud dispersion in the 1193 reference frame.
                sigma = np.hypot(x[3], b * scale / np.sqrt(2.0))
                col = self.t["dnh"] * self.abundance * level
                strength = Transition(wave, f, 28.085).strength
                profile = np.exp(-0.5 * ((v - mean) / sigma) ** 2)
                tau += strength * scale / (np.sqrt(2 * np.pi) * sigma) * (profile @ col)
            return 0.5 * np.dot(weights, np.exp(-tau))

        v = np.array([-500.0, -300.0, -100.0])
        f = RelativeFlux(
            self.wind, v, np.full(v.size, 1193), b=b, sigma_inst=0.0, dv=1.0, blends=True
        )
        expected = np.array([transmission(k, 40.0) for k in v]) / transmission(620.0, 180.0)
        np.testing.assert_allclose(f.predict(x)[0], expected, atol=2.0e-4)

    def test_size_cut_uses_physical_radius(self):
        alpha = 10.0 ** self.x[4]
        w = Wind(self.wind.host, sizemax=0.002)
        _, status = w.predict(self.x[:4], return_status=True)
        self.assertEqual(status[0], -7)  # reference cloud too large
        m = Wind(w.host, sizemax=0.002, drag=alpha * 0.5, turb=alpha * 0.1)
        scaled = self.x.copy()
        scaled[2] += 3.0 * self.x[4]
        scaled[4] = 0.0
        f = Flux(w, [-380.0], [1526]).predict(self.x)
        g = Flux(m, [-380.0], [1526]).predict(scaled)
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_allclose(f, g, atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
