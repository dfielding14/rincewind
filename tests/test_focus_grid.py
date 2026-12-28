"""Position and move the pressure-bearing layers of a live radiating cloud."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.clouds import Clouds
from rincewind.radiation.atoms import EV, K_B, M_H
from rincewind.radhydro import focus


class FocusTests(unittest.TestCase):
    def test_columns_to_mass_and_prescribed_skin(self):
        fronts = focus.Fronts(0., np.inf, np.inf)
        # Equally spaced radial cuts in a uniform sphere.
        assert_allclose(focus.layers(fronts, 1.e22, 4), np.diff(np.linspace(0., 1., 5)**3))
        inner = .8*np.diff(np.linspace(0., 1., 4)**3)
        assert_allclose(focus.layers(fronts, 1.e22, 4, skin=.2), np.r_[inner, .2])
        dark = fronts._replace(ionized=1.e-24)
        assert_allclose(focus.layers(dark, 1.e22, 4), focus.layers(fronts, 1.e22, 4))
        narrow = focus.Fronts(1.e13, 3.e21, 1.e20)
        w = focus.layers(narrow, 1.e22, 16, minimum=1.e-5)
        self.assertGreaterEqual(min(w), 1.e-5)
        self.assertAlmostEqual(sum(w), 1.)
        with self.assertRaises(ValueError):
            focus.layers(fronts, 1.e22, 1, skin=.2)

    def test_move_material_and_energy_inside_skin(self):
        net = plasma(np.array([12.4, 18.])*EV)
        clouds = Clouds(0., 0., 1.e29, 1.e10, f_mix=0., f_cool=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, layers=(.4, .4, .2), exchange_depth=.2,
                          internal=rh.CloudTurbulence(1.e4), response=1./3.,
                          dust=dust.mixture(net, sizes=1), molecular=rh.Molecular(.5), implicit=True)
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        s = w.initial(.01, 1.e6, clouds=rh.CloudSeed(1.e-25, temperature=100., pressure_ratio=1.2))
        e = s.medium
        C = e.cold
        row = C[..., 5:].reshape(*C.shape[:2], 3, -1)
        # Give the two initially equal inner masses dissimilar inventories.
        change = row[..., 0]*np.array([.6, -.6, 0.])
        row = row.at[..., 0].add(-change).at[..., len(net.weight)].add(change)
        row = row.at[..., -1].multiply(np.array([.7, 1.3, 1.]))
        C = C.at[..., 5:].set(row.reshape(C[..., 5:].shape))
        s = s._replace(medium=e._replace(cold=C, cloud_K=e.cloud_K*np.array([.5, 1.5, 1.])))
        new, t = focus.remap(w, s, (.5, .1, .2, .2))
        self.assertEqual(len(w.options.medium.layers), 3)
        self.assertEqual(len(new.options.medium.layers), 4)
        assert_array_equal(t.medium.cold[..., :5], C[..., :5])
        after = t.medium.cold[..., 5:].reshape(*C.shape[:2], 4, -1)
        assert_allclose(after[..., 0, :], row[..., 0, :]+.25*row[..., 1, :], rtol=3.e-15)
        assert_allclose(after[..., -1, :], row[..., -1, :], rtol=3.e-15)
        assert_allclose(after.sum(-2), row.sum(-2), rtol=3.e-15)
        assert_allclose(t.medium.cloud_K.sum(-1), s.medium.cloud_K.sum(-1))
        assert_allclose(t.medium.cloud_V.sum(-1), s.medium.cloud_V.sum(-1))
        assert_allclose(new.phases(t)["cloud_radius"], w.phases(s)["cloud_radius"])
        with self.assertRaisesRegex(ValueError, "exchange_depth"):
            focus.remap(w, s, (.6, .4))

    def test_follow_an_ionizing_pulse_and_resume(self):
        pc, yr = 3.086e18, 3.15576e7
        net = rh.hydrogen([16., 22.])
        clouds = Clouds(0., 0., 1.e28, .6*K_B*100./M_H, f_mix=0., f_cool=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, layers=(.5, .3, .2), molecular=rh.Molecular(.8), implicit=True)
        w = rh.Wind([0., pc, 2.*pc], pc, net, medium=model, photons=1.e45, self_light=False)
        seed = w.initial(.01, 1.e6, ions=[0., 1.], clouds=rh.CloudSeed(1.e-26, temperature=100.))
        s = w.advance(seed, 50.*yr)
        signature = w._signature
        split, u = focus.adapt(w, s, 0, width=1.e18, refine=True)
        self.assertEqual(len(split.options.medium.layers), 5)
        def recombination(wind, state):
            q = wind.phases(state)
            return np.sum((q["mass"]*q["ne"]**2/q["density"]/q["temperature"])[:, 1:], axis=1)
        assert_allclose(recombination(split, u), recombination(w, s), rtol=1.e-13)
        new, t = focus.adapt(w, s, 0, width=1.e18)
        self.assertNotEqual(signature, new._signature)
        assert_array_equal(t.medium.h2_total, s.medium.h2_total)
        assert_allclose(t.medium.h2_rate.sum(1), s.medium.h2_rate.sum(1))
        assert_allclose(new.phases(t)["cloud_radius"], w.phases(s)["cloud_radius"])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"front.npz"
            new.save(t, path)
            with self.assertRaises(ValueError):
                w.resume(path)
            saved = replace(model, layers=new.options.medium.layers)
            restored = rh.Wind([0., pc, 2.*pc], pc, net, medium=saved,
                               photons=1.e45, self_light=False)
            t = restored.advance(restored.resume(path), 100.*yr)
        pairs = new.transfers(t)["h2_initial"].sum()
        self.assertGreater(new.transfers(t)["h2_euv"].sum(), w.transfers(s)["h2_euv"].sum())
        r = new.residuals(t)
        assert_allclose(r["h2"]/pairs, 0., atol=1.e-12)
        assert_allclose(r["energy"]/seed.initial[2], 0., atol=1.e-12)
        assert_allclose(r["photons"]/t.photons[0], 0., atol=1.e-12)
