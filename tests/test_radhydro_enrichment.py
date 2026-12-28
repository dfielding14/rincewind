"""An independent homogeneous plasma calibrates the mixed wind chemistry."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds
from rincewind.radhydro import Medium, Wind, interface, plasma
from rincewind.radiation.atoms import K_B, M_H


def network(oxygen):
    """Synthetic H/O rates with O photoionization and emission by O⁺."""
    impact = np.zeros((2, 11))
    impact[:, 2] = 1.e-9
    neutral = np.zeros_like(impact)
    neutral[:, 3] = 1.e-20
    sigma = np.zeros((11, 1))
    sigma[2, 0] = 1.e-18
    threshold = np.full(11, 13.6)
    threshold[[1, 10]] = 0.
    rates = dict(Z=[1, 8], abundance=[1., oxygen], atomic_weight=[1., 16.],
                 logT=[2., 8.], energy=[20.], threshold=threshold, sigma=sigma,
                 impact=impact, recombination=np.zeros_like(impact), cool_H0=neutral)
    emission = np.zeros((2, 11, 2))
    emission[:, 3] = [1.e-20, 3.e-20]
    return plasma(rates, emission)


class EnrichedWind(unittest.TestCase):
    def test_invalid_sources(self):
        args = ([0., 1.e18, 2.e18], 2.e18, network(.01))
        for factors in ({1: 3.}, {6: 3.}, {8: -1.}, {8: np.nan}):
            with self.subTest(factors=factors), self.assertRaises(ValueError):
                Wind(*args, enrichment=factors)
        with self.assertRaises(ValueError):
            Wind(*args, enrichment={8: 3.}, mode="cie", cie_curve=([100., 1.e8], [0., 0.]))
        self.assertIsNone(Wind(*args, enrichment={8: 1.}).inputs.enrichment)

    def test_uniform_injection_matches_independent_mixture(self):
        R, dt, T = 2.e18, 1.e8, 1.e4
        grid = ([0., .5*R, R], R)
        base, mixed = network(.01), network(.02)
        x = np.zeros(11)
        x[[1, 2]] = 1.  # H⁺ and O⁰
        # Add one H nucleus per cm³ at O/H = 0.03 and the ambient temperature.
        rate = (4.*np.pi/3.)*R**3/dt
        mass = rate*M_H*(1.+16.*.03)
        power = rate*1.5*K_B*T*(2.+.03)
        for mode in ("cie", "nei"):
            with self.subTest(mode=mode):
                options = dict(mode=mode, temperature_floor=T, field_tol=1.e-8,
                               photons=1.e46 if mode == "nei" else 0.)
                wind = Wind(*grid, base, mass=mass, power=power, enrichment={8: 3.},
                            injected=x if mode == "cie" else None, **options)
                control = Wind(*grid, mixed, **options)
                initial = wind.initial(1., T, ions=x)
                assert_allclose(wind.profile(initial)["fractions"] @ base.members, 1.)
                end = wind.advance(initial, dt)
                ref = control.advance(control.initial(2., T, ions=x), dt)
                self.assertEqual(end.steps, 1)
                self.assertEqual(ref.steps, 1)
                q, expected = wind.profile(end), control.profile(ref)
                assert_allclose(q["nH"], 2.)
                assert_allclose(q["temperature"], T)
                assert_allclose(q["ne"], expected["ne"])
                assert_allclose(end.ions*base.weight, ref.ions*mixed.weight, rtol=1.e-8)
                self.assertGreater(end.floor_heat, 0.)
                assert_allclose(end.floor_heat, ref.floor_heat, rtol=1.e-8)
                self.assertGreater(end.energy[0], 0.)
                assert_allclose(end.energy[0], ref.energy[0], rtol=1.e-8)
                assert_allclose(end.photons, ref.photons, rtol=1.e-8)
                if mode == "nei":
                    self.assertGreater(end.photons[2, 0], 0.)
                    self.assertTrue(np.all(q["fractions"][:, 2:4] > 0.))
                self.assertEqual(end.element_out.shape, (2, 2))
                residual = wind.residuals(end)
                assert_allclose(residual["element_mass"]/(dt*mass), 0., atol=1.e-12)
                assert_allclose(residual["energy"]/(dt*power), 0., atol=1.e-12)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"wind.npz"
            wind.save(end, path)
            assert_allclose(wind.resume(path).element_out, end.element_out)

    def test_capture_with_neutral_colliders(self):
        # H stays neutral on this CIE path. Both n(H) and n(O⁺) per gram change.
        base, rich = network(.01), network(.03)
        theta, P = 1.e12, 1.e-10
        clouds = Clouds(0., 0., 1.e28, theta, law=MixingParcel(cooling_path=True))

        def rates(net, enrichment):
            w = Wind([0., 1.e18, 2.e18], 1.e18, net, mode="cie",
                     enrichment=enrichment, medium=Medium(clouds=clouds))
            x = np.zeros((1, 12))  # ions followed by layer enthalpy
            x[0, [0, 3]] = rich.nuclei/net.nuclei
            s = SimpleNamespace(passive_hot=x, passive_cold=x, temperature=theta,
                                pressure=P, confining=P, rho=P/(100.*theta), slip=0.,
                                temperature_ratio=100., active=True, present=np.array([True]))
            return interface.cooling_times(w.inputs, w.options, s)

        test, control = rates(base, {8: 3.}), rates(rich, None)
        for key in ("inv_cool", "inv_capture"):
            self.assertGreater(control[key][0], 0.)
            assert_allclose(test[key], control[key], rtol=1.e-10)
