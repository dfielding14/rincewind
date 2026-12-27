"""Scattered light, grain work and finite photon storage in a coupled wind."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.clouds import Clouds
from rincewind.geometry import Flared
from rincewind.radhydro import CloudSeed, Medium, Wind, intensity
from rincewind.radhydro import charge, coupling, irradiance, matter, rays
from rincewind.radiation.atoms import EV

R = 3.e20
edges = np.linspace(0., 2*R, 11)


def mixture(kappa=5.e4):
    net = plasma(np.array([5., 10.])*EV)
    k = np.full((1, 2, 2), kappa)
    area = dust.Optics(np.array([1.e-5]), k*[0., 1.], 2*k, k)
    grains = dust.mixture(net, sizes=[1.e-5], optics=area)
    return net, grains


class WindScattering(unittest.TestCase):
    def test_configuration(self):
        net, m = mixture()
        with self.assertRaises(ValueError):
            Wind(edges, R, net, medium=Medium(scattering=True))
        with self.assertRaises(ValueError):
            Wind(edges, R, net, medium=Medium(scattering=True, dust=m), mode="cie")

    def test_ledgers(self):
        net, m = mixture()
        model = Medium(dust=m, scattering=True, ambient_dust=1., layers=3,
                       clouds=Clouds(1.e18, 2.e6, 1.e33, 7.e11))
        sphere = dict(material_face=5, light_travel=True)
        tube = dict(tube=4, geometry=Flared(R, 2*R, 1.), screen=np.full((10, 2), .01/R))
        for geometry in (sphere, tube):
            model = replace(model, implicit=geometry is tube)
            w = Wind(edges, R, net, medium=model, photons=1.e50, background=10.,
                     max_step=5.e9, **geometry)
            s = w.initial(.2, 1.e6, 1.e7, clouds=CloudSeed(1.e-26, 1.e7))
            s = w.advance(s, 1.e10)
            self.assertGreater(w.transfers(s)["scattering_work"], 0.)
            self.assertEqual(s.photons[2, 0], 0.)
            self.assertGreater(s.photons[2, 1], 0.)
            res = w.residuals(s)
            assert_allclose(res["photons"]/s.photons[0], 0., atol=2.e-13)
            assert_allclose(res["energy"]/s.initial[2], 0., atol=2.e-13)
            assert_allclose(res["light_energy"]/(s.photons[0]@net.photon), 0., atol=2.e-13)
            if w.geometry is None:
                number, radiant = np.split(rays.inventory(s.stored), 2)
                assert_allclose(number, radiant, rtol=1.e-4)
                self.assertTrue(np.any(radiant < number))
                self.assertGreater(intensity(w, s, [1.5*R])["scattered"].sum(), 0.)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"wind.npz"
                    w.save(s, path)
                    copy = w.resume(path)
                for x, y in zip(s.stored, copy.stored):
                    assert_array_equal(x, y)
            else:
                scale = s.photons[0]*net.photon/rays.C
                assert_allclose(res["light_momentum"]/scale, 0., atol=2.e-13)
                self.assertGreater(w.transfers(s)["shielded_light"], 0.)

    def test_opaque_cloud_recoil(self):
        # A dilute population of identical opaque spheres. An isotropic
        # layer source gives no net vector impulse inside its own cloud.
        net, m = mixture(5.e6)
        stars = np.array([0., 1.e50])
        for layers in (1, 4):
            model = Medium(dust=m, scattering=True, layers=layers,
                           clouds=Clouds(0., 2.e6, 1.e34, 7.e11))
            w = Wind(edges, R, net, medium=model, photons=stars)
            s = w.initial(.2, 1.e6, clouds=CloudSeed(1.e-34, 1.e7))
            p, g = w.inputs, w.inputs.grid
            a = matter.phases(g, s.U, s.ions, s.medium, model.layers)
            y = matter.fractions(net, a)
            ne, T = matter.thermal(net, a, y)
            opt = irradiance.optics(p, model, a, s.medium)
            field = irradiance.field(
                p, w.options, g, p.chords, a, s.medium, opt, 1.e4, stars, None,
                y.reshape(-1, len(net.weight)), ne.ravel(), charge.interval(net.logT, T.ravel()))
            self.assertLess(field.scattering.error, w.options.field_tol)
            area, volume, diameter, _, scatter = opt
            total = (area+scatter)[:, 1:, 1].sum(-1)
            tau = total*diameter[0]/volume[0].sum(-1)
            self.assertGreater(tau.min(), 5.)
            # Exact disk average of a uniform sphere, independent of quadrature.
            intercepted = 1.-2.*(1.-(1.+tau)*np.exp(-tau))/tau**2
            cross = intercepted*.25*np.pi*diameter[0]**2*s.medium.cold[0, :, 4]
            dark = np.zeros((len(total), 2))
            beam, _ = coupling.transport(g, p.chords, dark, stars, dark, p.background)
            momentum = beam.radial[:, 1]*net.photon[1]/(rays.C*g.volume)
            force = field.force.reshape(a.mass.shape)[:, 1:].sum(-1)
            assert_allclose(force, cross*momentum, rtol=3.e-4)
            # Equal absorption and transport scattering give equal recoil.
            expected = .5*force*(1.e7 + .5*1.e4*force/a.mass[:, 1:].sum(-1))
            assert_allclose(field.scattering.work.sum(-1), expected, rtol=1.e-12)
            if layers > 1:
                flux = field.flux.reshape(*a.mass.shape, -1)[..., 1]
                self.assertTrue(np.all(flux[:, -1] > 2.*flux[:, 1]))
