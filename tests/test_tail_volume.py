"""A cloud with a finite, solid wake."""

from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds
from test_entropy_drive import example


class CapsuleTest(unittest.TestCase):
    def test_capsule_and_its_radiating_surface_fit(self):
        z = np.array([0., .125, .5, .99, 1.])
        R = 3.
        a = R*np.cbrt(z)
        volume = 4.*np.pi*R**3/3.
        law = CloudTail(capsule=True)
        for length in (0., .01, 1., 500.):
            shape = 1.+length/(2.*R)
            active = law.active_shape(z, shape)
            L = 2.*R*(active-1.)
            wake = np.pi*a**2*L
            assert_allclose(wake, np.minimum((1.-z)*volume, np.pi*a**2*length))
            assert_allclose(np.asarray(L)[[0, -1]], 0.)
            area = 4.*np.pi*R**2*law.mixing_area(z, active)
            assert_allclose(area, 4.*np.pi*a**2+2.*np.pi*a*L)
            # A planar layer of thickness epsilon*a requires this volume
            # times epsilon, even with multiple windward patches.
            assert_allclose(area*a, 3.*z*volume+2.*wake)
        with self.assertRaisesRegex(ValueError, "capsule"):
            CloudTail(capsule="on")

    def test_obstruction_follows_the_new_length(self):
        law = CloudTail(capsule=True, overlap="chord", bow_shock=True)
        z = np.array([.25, .75])
        R = np.array([1., 2.])
        V, N = 100., np.array([3., 1.])
        shape = 50.
        mach2 = 4.
        a = R*np.cbrt(z)
        solid = 4.*np.pi*R**3/3.
        L = (1.-z)*solid/(np.pi*a**2)
        gap = (V-N*solid)/(np.pi*N*R**2)
        exposed = gap*(-np.expm1(-L/gap))
        width = .25+.75/mach2
        expected = (a**2+.5*width*a*exposed)/R**2
        # Each cell contains one stream. For similar fragments, radius,
        # length and free path scale together. Total area grows by ten.
        for scale in (1., 10.):
            area = law.capture_area(z, shape, mach2, R/scale, N*scale**3, V)
            assert_allclose(area, expected, rtol=1.e-13)

    def test_windward_capture_and_profiles(self):
        first, _ = example(shock=True)
        gas = first.options.medium
        law = replace(gas.clouds.law, annuli=3, overlap="chord",
                      bow_shock=True, capsule=True)
        cfg = replace(gas, clouds=replace(gas.clouds, law=law), skin_heat=.03)
        metadata = {"cloud_"+k: v for k, v in cfg.clouds.metadata().items()}
        self.assertEqual(Clouds.from_run(metadata), cfg.clouds)
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen([13.6, 54.4, 500.]), medium=cfg)
        state = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], eddies=(3.e6, 1.e17),
                          clouds=rh.CloudSeed(1.e-25, temperature=1.5e4))
        c = state.medium
        state = state._replace(medium=c._replace(surface=10.*c.surface,
                                                 retained_mass=.8*c.retained_mass))
        s, rates = rh.cloud_rates(w, state)
        broad = replace(law, capsule=False)
        original = broad(s, cfg.clouds, None)
        new = law.shares(s)*rates.grow
        old = broad.shares(s)*original.grow
        assert_allclose(new[1:], old[1:])
        self.assertTrue(np.all(new[0] < old[0]))
        assert_allclose(rates.loss, original.loss)
        assert_allclose(rates.drag, original.drag)
        p = w.phases(state)
        assert_allclose(p["cloud_stretch_length"], 18.*s.radius)
        assert_allclose(p["cloud_tail_length"], (4./3.)*s.radius*.2/.8**(2./3.))
        assert_allclose(p["capture_area"], 4.*np.pi*s.N*s.radius**2*law.exposed(s))
        bound = rh.windward_bounds(w, state)
        assert_allclose(bound["uptake"], rates.grow)
        self.assertTrue(np.all(bound["maximum_uptake"] >= rates.grow))
        end = w.advance(state, 1.e7)
        self.assertGreater(w.transfers(end)["skin_heat"], 0.)
        self.assertGreater(end.medium.interface.sum(), 0.)
        err = w.residuals(end)
        assert_allclose(err["energy"]/end.initial[2], 0., atol=1.e-11)
        assert_allclose(err["photons"]/end.photons[1].sum(), 0., atol=1.e-11)
