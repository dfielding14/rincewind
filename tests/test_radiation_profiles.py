"""Energy, ion transport and source budgets on prescribed and computed gas profiles."""

import io
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radiation import EV, Units, blackbody, check_budgets, cross_sections, evolve, groups
from rincewind.radiation.ionization import volumes
from rincewind.wind import simulate


def profiles():
    # A source, one moving face, an outer reservoir and an inner sink.
    x = np.array([[.05, .1, .25, 1.], [.05, .1, .2, 1.], [.05, .1, .3, 1.]])
    U = np.zeros((3, 3, 4))
    U[..., 0] = volumes(x)
    q = np.zeros_like(U)
    q[..., 0] = 1.
    q[..., 2] = [1., .3, .02]
    return dict(t=np.array([1., 1.2, 1.5]), edges=x, U=U, q=q, rsrc=.1, sonic=.1,
                inner_flux=np.array([[-1.], [-1.001], [-1.002]]), source=[.01, 0., 1., .01],
                shell_radiated=np.array([[.2, .1, 0.], [.21, .4, 0.], [.22, .7, 0.]]))


class WindRadiation(unittest.TestCase):
    def setUp(self):
        self.units = Units(1.e19, 1.e7, 1.e32)
        self.bins = groups(1)
        self.stars = blackbody(self.bins, 4.e4, 1.e46)

    def test_moving_volumes_mixture_and_time_varying_stars(self):
        a = profiles()
        Q = np.stack((self.stars, self.stars*0))
        b = evolve(a, self.units, self.bins, Q, substeps=3, remap_order=2,
                   distributed=True, save_flux=True)
        self.assertEqual(b["fractions"].shape, (3, 3, 5))
        assert_allclose(b["fractions"][..., :2].sum(-1), 1., rtol=1.e-13)
        assert_allclose(b["fractions"][..., 2:].sum(-1), 1., rtol=1.e-13)
        self.assertTrue(np.all(b["fractions"] >= 0))
        self.assertGreater(b["advected"].max(), 0)
        assert_allclose(b["photo_rate"], b["flux"] @ cross_sections(b["energy"]).T)
        assert_allclose(b["emitted"][:, 0], Q*np.diff(b["t"])[:, None])
        self.assertGreater(b["heat"][:, 1].sum(), 0.)
        self.assertEqual(b["heat"][1, 0].sum(), 0.)
        self.assertGreater(b["wind_fraction"][-1].sum(), 0.)
        errors = check_budgets(b)
        self.assertLess(errors.pop("ions"), 1.e-7)
        self.assertLess(max(errors.values()), 1.e-12)

    def test_custom_spectrum_and_switches(self):
        def line(bins, temperature, luminosity):
            return luminosity[:, None]/(20*EV)

        # The only group has center energy 20 eV. All cooling enters it.
        b = evolve(profiles(), self.units, [16., 25.], [0.], cooling=line)
        assert_allclose(b["bolometric"].sum(axis=1), b["emitted"][:, 1, 0]*20*EV)
        self.assertTrue(np.all(b["unmodeled"] >= 0.))
        assert_allclose(b["photoionized"][:, 1, :, 1:], 0., atol=0.)
        s = evolve(profiles(), self.units, self.bins, self.stars, cooling=None)
        self.assertNotIn("flux", s)
        assert_allclose(s["emitted"][:, 1], 0.)
        assert_allclose(s["unmodeled"], s["bolometric"])
        with self.assertRaisesRegex(ValueError, "exceeds"):
            evolve(profiles(), self.units, [18., 30.], [0.], cooling=line)

    def test_input_guards(self):
        for key in ("geometry_kind", "cold_U", "cold_classes"):
            with self.assertRaises(ValueError):
                evolve(dict(profiles(), **{key: 1}), self.units, self.bins, self.stars)
        a = profiles()
        a["U"] *= .8
        with self.assertRaisesRegex(ValueError, "spherical"):
            evolve(a, self.units, self.bins, self.stars)
        with self.assertRaisesRegex(ValueError, "fractions"):
            evolve(profiles(), self.units, self.bins, self.stars, initial=np.ones(5))

    def test_archived_wind(self):
        u = Units(3.e21, 2.3e7, 7.e38)
        run = simulate(n=32, end=.005, frames=3, subcycle_enabled=False)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **run)
        buffer.seek(0)
        with np.load(buffer) as a:
            b = evolve(a, u, self.bins, 1.e4*self.stars)
        assert_allclose(b["bolometric"].sum(), u.energy*run["radiated"][-1])
        self.assertTrue(np.all(b["absorbed"].sum(axis=(0, 2)) > 0))
        self.assertLess(max(check_budgets(b).values()), 1.e-7)
