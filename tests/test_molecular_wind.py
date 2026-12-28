"""Molecular radiation, grain chemistry and heat in the live cgs wind."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.clouds import Clouds
from rincewind.radhydro import (CloudSeed, Medium, Molecular, Wind, columns, h2, h2_rates,
                                intensity, lyman_werner as lw, rotation)
from rincewind.radiation.atoms import EV


class MolecularWind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net = plasma(np.array([12.4, 18.])*EV)
        # Leave other atoms inert. H I and H₂ compete above both edges.
        net.sigma[0, 1] = 2.8e-18
        net.binding[1] = net.weight[1]*13.6*EV
        grains = dust.mixture(net, sizes=1, pe=0., cooling=0., sticking=0.)
        clouds = Clouds(0., 0., 1.e29, 8.e9, f_mix=0., f_cool=0., c_drag=0.)
        medium = Medium(dust=grains, clouds=clouds, layers=(.9, .1), implicit=True,
                        molecular=Molecular())
        R = 3.e18
        cls.wind = Wind([0., R, 2.*R], R, net, medium=medium, field_tol=1.e-9,
                        photons=[1.e46, 1.e42], screen=np.full((2, 2), 1.e-20))
        ions = (net.electrons == 0.).astype(float)
        ions[:2] = 0., 1.
        cls.start = cls.wind.initial(.5, 1.e6, ions=ions, clouds=CloudSeed(1.e-25, 2.e7, 100.))
        cls.end = cls.wind.advance(cls.start, 1.e10)

    def test_grains_form_molecules_and_light_splits_them(self):
        w, s = self.wind, self.end
        q = w.phases(s)
        nuclei = q["mass"]*w.inputs.plasma.nuclei[0]
        x = q["fractions"]
        assert_allclose(x[..., 0]+x[..., 1]+x[..., -1], 1., rtol=2.e-12)
        assert_allclose(2.*q["nH2"]/q["nH"], x[..., -1])
        self.assertTrue(np.all(x[:, 1:, -1] > 0.))
        self.assertTrue(np.all(x[:, 1, -1] > x[:, 2, -1]))
        self.assertTrue(np.all(q["temperature"][:, 1:] > 100.))
        area = h2.grain_area(q, w.inputs.medium.grains)
        R = h2.formation(q["temperature"], 20., area)
        expected = nuclei*R*q["nH"]*x[..., 0]
        assert_allclose(q["h2_formed"], expected, rtol=1.e-5)
        N = columns(w, s, 0., by_phase=True)
        self.assertGreater(N[0, 1, -1], 0.)
        light = intensity(w, s, 0., transmission=True)
        self.assertEqual(light["stars"].shape, (1, 2))
        self.assertTrue(np.all(light["transmission"] < 1.))
        separate = intensity(w, s, 0., transmission=True, subgroups=True)
        groups = w.inputs.medium.molecular
        assert_allclose(groups.join(separate["stars"], 2), light["stars"])
        assert_allclose(groups.join(groups.weight*separate["transmission"], 2), light["transmission"])

    def test_gross_heat_and_photon_budgets(self):
        w, s = self.wind, self.end
        t = w.transfers(s)
        F, L, I, C = (t["h2_"+name].sum() for name in ("formed", "lw", "euv", "collisional"))
        self.assertTrue(F > L > 0. and I > 0.)
        pumped, ionized = t["h2_pumped"].sum(), t["h2_ionized"].sum()
        assert_allclose([L, I], [lw.YIELD*pumped, ionized], rtol=2.e-9)
        self.assertTrue(np.all(np.asarray(s.photons[2]) > [pumped, ionized]))
        expected = EV*(.2*F+.4*L)+(18.*EV-h2_rates.IP)*I-rotation.D0*C
        work = t["h2_lw_work"].sum()
        self.assertGreater(work, 0.)
        actual = (t["h2_absorbed"]-t["h2_emitted"]+t["h2_cooling"]).sum()-work
        actual += rotation.D0*(F-L-I-C)
        assert_allclose(actual, expected, rtol=5.e-8)
        r = w.residuals(s)
        assert_allclose(r["h2"]/F, 0., atol=3.e-12)
        assert_allclose(r["energy"]/s.initial[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/s.photons[0], 0., atol=2.e-12)

    def test_resume_and_incompatible_options(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"h2.npz"
            self.wind.save(self.end, path)
            resumed = self.wind.resume(path)
            assert_array_equal(resumed.medium.h2_total, self.end.medium.h2_total)
        model = self.wind.options.medium
        for options in (dict(implicit=False), dict(scattering=True), dict(clouds=None)):
            with self.assertRaises(ValueError):
                replace(model, **options)
        for options in (dict(fraction=-.1), dict(efficiency=1.1), dict(formation_heat=5.*EV)):
            with self.assertRaises(ValueError):
                Molecular(**options)
        with self.assertRaisesRegex(ValueError, "original atomic plasma"):
            Wind([0., 1., 2.], 1., self.wind.inputs.plasma)
