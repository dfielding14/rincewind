"""Cold-face pressure work and wind uptake at an oblique shock."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import cloud_ratios, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds
from rincewind.radhydro import entropy_drive


class CompressionTest(unittest.TestCase):
    def test_invert_pressure_and_close_work_budget(self):
        # Prescribe exact density ratios and final random pressure fractions.
        y = np.geomspace(1., 1.e6, 25)[:, None]
        f = np.linspace(0., 1., 257)**5
        p = 1.e12
        thermal = p*(1.-f)/y
        start = p*f/y**(5./3.)
        final = p*f/y
        work = jax.jit(entropy_drive.compression_work)(p, thermal, start, final)
        self.assertTrue(np.all(work["allowed"]))
        assert_allclose(work["ratio"]/y, 1., rtol=1.e-13)
        assert_allclose(work["variance"], final, rtol=1.e-13)
        assert_allclose(work["stored"], 1.5*(final-start), rtol=1.e-13)
        assert_allclose(work["slow"], thermal*np.log(y)+work["stored"])
        assert_allclose(work["stored"]+work["directed"]+work["loss"], work["piston"])
        self.assertTrue(np.all(work["loss"] >= thermal*np.log(y)))
        self.assertTrue(np.all(work["piston"] >= work["slow"]))

    def test_pressure_threshold_and_variance_ceiling(self):
        # At p=40 the exact solution has y=8 and S=4.
        work = entropy_drive.compression_work([1., 2., 40., 40.1], 1., 1., 4.)
        assert_array_equal(work["allowed"], [True, True, True, False])
        assert_allclose(work["ratio"][:3], [1., 1., 8.])
        assert_allclose(work["stored"][:3], [0., 0., 4.5])
        assert_allclose(work["piston"][:3], [0., 0., 35.])
        self.assertGreater(work["variance"][3], 4.)
        weak = entropy_drive.compression_work([2., 2.1], 1., 1., .5)
        assert_array_equal(weak["allowed"], [True, False])
        self.assertFalse(rh.EntropyDrive(.1, .2, .3, 4).reversible_compression)
        with self.assertRaisesRegex(ValueError, "reversible_compression"):
            rh.EntropyDrive(reversible_compression="yes")

    def test_windward_uptake_and_power(self):
        law = CloudTail(thin_front=1., postshock=True, shock_pressure=True, annuli=3)
        gas = rh.Medium(clouds=Clouds(0., 0., 1.e29, 8.e11, law=law, f_cool=1., f_mix=1.),
                        slip_heat=1., implicit=True, interface_light="path",
                        skin_heat=.03, layer_support=1.,
                        internal=rh.CloudTurbulence(1.e6, drag=0.),
                        turbulence=Cascade(.1, 1.e17), displacement=rh.Displacement(1.e24))
        net = rh.hydrogen([13.6, 54.4, 500.])
        for enabled in (False, True):
            drive = rh.EntropyDrive(reversible_compression=enabled)
            cfg = replace(gas, shear_drive=drive)
            w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
            start = w.initial(1., 1.e6, np.array([5.e7, 1.e6]), ions=[0., 1.],
                              eddies=(2.6e6, 1.e17),
                              clouds=rh.CloudSeed(1.e-25, temperature=1.5e4))
            s, rates = rh.cloud_rates(w, start)
            blend = cloud_ratios.blends(s, cfg.clouds)
            P, cold, hot = entropy_drive.edges(cfg, s, blend)
            work = entropy_drive.compression_work(P/s.cold_pressure*s.temperature,
                                                  s.temperature, s.face_variance, hot)
            self.assertTrue(work["allowed"][1, 0, 0])
            self.assertFalse(work["allowed"][2, 0, 0])
            uptake = rates.grow*law.shares(s)
            self.assertGreater(uptake[1, 0, 0], 0.)
            if enabled:
                self.assertGreater(cold[1, 0, 0], s.face_variance[0, 0])
                self.assertEqual(uptake[2, 0, 0], 0.)
                with self.assertRaisesRegex(ValueError, "positive uptake"):
                    rh.driven_layer(w, start, 0, path=2)
            else:
                assert_allclose(cold[1, 0, 0], s.face_variance[0, 0])
                self.assertGreater(uptake[2, 0, 0], 0.)
            self.assertTrue(np.all(np.diff(cold, axis=0) >= 0.))
            bounds = rh.windward_bounds(w, start)
            for key in ("uptake", "power"):
                self.assertTrue(np.all(bounds[key] <= bounds["maximum_"+key]*(1.+1.e-10)))
                assert_allclose(bounds[key][:, 1], bounds["ambient_"+key][:, 1])

            eddies = 2.5*hot*rates.grow
            book = SimpleNamespace(grow=rates.grow, eddy_loss=eddies,
                                   radiation=2.*eddies, partial=0.)
            stir, heat, carried = entropy_drive.retain(cfg, s, book)
            delivered = 2.5*(cold*uptake).sum(0)
            assert_allclose(carried.sum(-1), delivered)
            assert_allclose(stir+heat, cfg.skin_heat*(book.radiation-delivered))
