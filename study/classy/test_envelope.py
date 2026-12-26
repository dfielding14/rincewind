"""Check closed budgets and both independent instrument predictions."""
import unittest

import numpy as np
from scipy.integrate import simpson

from .steady import HERE
from .envelope import MH, TC, PC, POWER, Envelope, budgets, InvalidWind
from .fit_envelope import JointFit, EXAMPLE


@unittest.skipUnless((HERE / "references/cooling.npz").exists(), "Prepare the Wiersma table first")
class EnvelopeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = JointFit()
        cls.launch = cls.model.launch(EXAMPLE)

    def test_total(self):
        p = self.model.wind.solve(**self.launch, faces=True)
        for conserved in budgets(p):
            np.testing.assert_allclose(conserved / conserved[0], 1.0, atol=2.0e-6)
        self.assertAlmostEqual(budgets(p)[-1][0] / POWER, 1.0)
        self.assertGreater(p["shed"][-1], p["pickup"][-1])
        self.assertGreater(p["pickup"][-1], 0.0)
        self.assertGreater(p["cold_rad"][-1], 0.0)
        self.assertGreater(p["warm_rad"][-1], 0.0)
        np.testing.assert_allclose(p["hot"] - p["hot"][0], p["shed"] - p["pickup"], atol=1.0e-12)

    def test_individual_reactions(self):
        # Integrate source expressions for the hot and cold streams
        # independently of the C++ derivative solver. The remaining warm
        # entries are then fixed by total conservation.
        w = Envelope(1000, area=0.03, stirred=0.05, cold_rate=6.0, require_heat=True)
        p = w.solve(**self.launch, faces=True)
        h, c, v, u, th, s = [p[k] for k in ("hot", "cold", "v", "u", "theta_h", "variance")]
        D, L, F, K, Z = [p[k] for k in ("d_pickup", "d_shed", "d_drag", "d_lock", "dlogP")]
        grav = w.host["vcirc"] ** 2
        b = c / p["group"]

        def check(flux, source, extra=0.0):
            delta = flux[-1] - flux[0]
            integral = simpson(source, x=w.x) + extra
            self.assertLess(abs(integral - delta) / max(abs(flux)), 1.0e-5)

        check(h * v, -h * (grav + th * Z) / v + L * u - D * v - F)
        check(c * (u + s / u), -c * (grav + TC * Z - 2 * s) / u + b * (D - L) * u + K)
        ah = v * v / 2 + 2.5 * th
        ac = u * u / 2 + 1.5 * s + 2.5 * TC
        aw = ac + 2.5 * TC * (p["temp_w"] / 1.0e4 - 1.0)
        check(
            h * ah,
            -h * grav - D * ah + L * aw - v * F + 0.95 * p["d_diss"] - p["d_heat"],
            extra=-p["hot_rad"][-1],
        )
        check(c * (ac + s), -c * (grav + TC * Z) + b * (D - L) * ac + u * K + b * p["d_stir"])

    def test_spheres_preserve_mass(self):
        w = self.model.wind
        p = w.solve(**self.launch)
        area = 4 * np.pi * (1000 * PC * p["r_kpc"]) ** 2
        dr = 1000 * PC * np.diff(w.edges)
        n_mean = p["cold"] * w.rate / (MH * area * p["u"] * 1e5)
        np.testing.assert_allclose(n_mean, p["nh_c"] * p["psi"] * p["fill"])
        for count in (100, 10000):
            cold, _, uv, column = w.spectra(p, count)
            np.testing.assert_allclose(4 / 9 * uv[1] * uv[2] * column, dr * n_mean)
            np.testing.assert_allclose(cold[1], 3.56e-25 * uv[4] * area * dr * n_mean)
        number_flux = p["fill"] * area * p["u"] / p["radius_pc"] ** 3
        np.testing.assert_allclose(number_flux / number_flux[0], 1.0)

    def test_heat_reacts_on_wind(self):
        w = self.model.wind
        p = w.solve(**self.launch, faces=True)
        r = 1000 * PC * p["r_kpc"]
        fac = MH * 1.0e15 * p["u"] / r
        rates = np.column_stack(
            [
                p["d_cold"] * fac / (p["cold"] * p["nh_c"]),
                p["d_warm"] * fac / (p["warm"] * p["nh_w"]),
            ]
        )[::2]
        replay = w.solve(**self.launch, net_cooling=rates, faces=True)
        np.testing.assert_allclose(replay["v"], p["v"], rtol=1.0e-5)
        smaller = w.solve(**self.launch, net_cooling=0.95 * rates, faces=True)
        self.assertGreater(abs(smaller["v"][-1] / p["v"][-1] - 1.0), 0.005)
        with self.assertRaises(InvalidWind):
            w.solve(**self.launch, net_cooling=3 * rates)

    def test_dilute_envelope_power(self):
        from .envelope_bound import loss_ratio, luminosity_floor

        nominal, relaxed = luminosity_floor()
        power = self.model.wind.power * POWER
        ratio, allowance = loss_ratio(1.0e5, 0.02, 10 ** (8.15 - 8.69))
        self.assertGreater((relaxed - allowance) * ratio / power, 2.0)
        ratio, allowance = loss_ratio(1.0e5, 0.1, 10 ** (8.15 - 8.69))
        self.assertLess((relaxed - allowance) * ratio / power, 1.0)

    def test_inner_impulse_cost(self):
        w = self.model.wind
        p = w.solve(**self.launch, faces=True)
        b = p["cold"] / p["group"]
        k = 0.5 / (8 * (1 / 3) * 0.1 * np.sqrt(p["temp_w"] / 1.0e4))
        dissipation = p["d_lock"] ** 2 / (b * (2 * p["d_pickup"] + k * p["d_shed"]))
        self.assertGreater(simpson(dissipation, x=w.x) / POWER, 2.0)

    def test_spectra_and_holdout(self):
        m = self.model
        ha, si = m.predict(EXAMPLE)
        self.assertEqual(ha.shape, (10,))
        self.assertEqual(si.shape, (29,))
        self.assertTrue(np.isfinite(m.loglike(EXAMPLE)))
        self.assertAlmostEqual(np.mean(si[m.uv.line == 1193]), 0.495, delta=0.01)
        self.assertAlmostEqual(m.optical.nuisance(ha)["total"][4:7].sum(), 31.9, delta=0.3)
        altered = si.copy()
        altered[~m.uv.use] = 0.2
        self.assertEqual(m.uv.loglike(si), m.uv.loglike(altered))


if __name__ == "__main__":
    unittest.main()
