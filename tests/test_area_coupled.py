"""Follow the projected area of grains through a layered, illuminated wind."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.clouds import Clouds
from rincewind.dust.optics import DENSITY
from rincewind.radhydro import CloudSeed, Medium, Molecular, Wind, h2, intensity, matter, multifluid, parcel
from rincewind.radiation.atoms import EV


R = 3.e18  # cm
DT = 1.e8  # s


class GrainAreaWind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = n = plasma(np.array([3.])*EV)
        # Absorption and transport scattering each subtend the geometric area.
        a = np.geomspace(1.e-6, 16.e-6, 129)
        k = .75/(a[:, None, None]*np.array(DENSITY)[None, :, None])
        g = dust.mixture(n, sizes=[2.e-6, 8.e-6], small_bins=1, mixing=True,
                         track_area=True, optics=(a, k, 2*k, k),
                         sputter=0., sticking=0., pe=0., cooling=0.)
        ions = (n.electrons == 0.).astype(float)
        ions[2:4] = .5  # equal C and C⁺ abundances
        clouds = Clouds(1.e22, 0., 1.e29, 8.e10, f_mix=0., f_cool=0., c_drag=0.)
        cls.model = Medium(clouds=clouds, layers=(.5, .5), cloud_ions=tuple(ions),
                           scattering=True, implicit=True, molecular=Molecular(),
                           dust=dust.charged(g, n, neutral=0., ion=.5))
        cls.wind = Wind([0., R, 2*R, 3*R], R, n, medium=cls.model, photons=1.e46,
                        age=[0., DT, 2*DT], cloud_scale=[0., 0., 1.])

    def seed_layers(self, temperature, velocity=0.):
        """Equal mass and count per bin, with a broader distribution in the core."""
        w = self.wind
        s = w.initial(.5, 1.e6, clouds=CloudSeed([0., 1.e-25, 0.], velocity, temperature))
        c = s.medium.cold
        row = matter.layers(c[..., 5:], self.model.layers)
        x, g = matter.unpack(w.inputs.plasma, row[..., :-1], self.model.dust)
        # Half the core grains have seed radius a, half have a/2. The
        # skin uses their volume-mean radius a (9/16)^(1/3) throughout.
        # At fixed mass both layers now need 16/9 times the seed count.
        area = g.area*np.array([10/9, (16/9)**(1/3)])[:, None]
        row = np.concatenate((x, g.mass, g.number*(16/9), area, row[..., -1:]), axis=-1)
        c = c.at[..., 5:].set(row.reshape(c[..., 5:].shape))
        return s._replace(medium=s.medium._replace(cold=c))

    def test_layer_chemistry_and_energy(self):
        w = self.wind
        s = self.seed_layers(100., 1.e6)
        before = w.phases(s)
        end = w.advance(s, DT)
        q, t, err = w.phases(end), w.transfers(end), w.residuals(end)
        # Hydrogen formation distinguishes the two distributions.
        area = h2.grain_area(before, self.model.dust)[1, 1:]
        assert_allclose(area[0]/area[1], (10/9)/(16/9)**(1/3))
        formed = q["h2_formed"][1, 1:]
        assert_allclose(formed[0]/formed[1], area[0]/area[1], rtol=.001)
        # Only ionized carbon sticks. All six elements balance per layer.
        x = q["fractions"][1, 1:]
        assert_allclose(x[:, 2], before["fractions"][1, 1:, 2], rtol=2.e-12)
        self.assertTrue(np.all(x[:, 3] < x[:, 2]))
        self.assertGreater(t["dust_accreted"][1, 0], 0.)
        self.assertGreater(q["grain_area"].sum(), before["grain_area"].sum())
        assert_allclose(q["elements"][1]/q["mass"][1, :, None], 1., rtol=2.e-12)
        self.assertGreater(t["scattering_work"], 0.)
        assert_allclose(err["dust_mass"]/t["dust_initial"][1], 0., atol=2.e-12)
        assert_allclose(err["photons"]/end.photons[0], 0., atol=2.e-12)
        assert_allclose(err["energy"]/end.initial[2], 0., atol=2.e-12)

    def test_remnants_and_fresh_clouds(self):
        w = self.wind
        s = self.seed_layers(1000.)  # too warm for graphite uptake
        # Make each cloud smaller than the remnant threshold at fixed inventory.
        cold = s.medium.cold.at[..., 4].multiply(200.)
        s = s._replace(medium=s.medium._replace(cold=cold))
        empty = w.advance(s, DT)
        q, t = w.phases(empty), w.transfers(empty)
        assert_array_equal(q["grain_area"][:, 1:], 0.)
        assert_allclose(t["dust_received"][0], t["dust_initial"][1], rtol=2.e-12)
        before = w.phases(s)
        for name in ("dust_mass", "grain_count", "grain_area"):
            assert_allclose(q[name][:, 0].sum(0), before[name].sum((0, 1)), rtol=2.e-12)

        # Through the center, each shell contributes twice its radial depth.
        tau = 2*R*np.sum(q["grain_area"][:, 0].sum(-1)/w.grid(empty).volume)
        absorption = replace(self.model, scattering=False)
        absorbing = Wind(w.grid(empty).edge, R, self.net, medium=absorption)
        for snapshot, depth in ((absorbing, tau), (w, 2*tau)):
            light = intensity(snapshot, empty, 0., transmission=True)
            assert_allclose(-np.log(light["transmission"]), depth, rtol=1.e-4)

        with TemporaryDirectory() as folder:
            path = Path(folder)/"wind.npz"
            w.save(empty, path)
            end = w.advance(w.resume(path), 2*DT)
        q = w.phases(end)
        assert_array_equal(q["grain_area"], w.phases(w.advance(empty, 2*DT))["grain_area"])
        fresh = q["grain_area"][:, 1:]
        self.assertGreater(fresh.sum(), 0.)
        assert_allclose(fresh, np.pi*self.model.dust.size**2*q["grain_count"][:, 1:], rtol=2.e-12)

    def test_unsupported_grain_processing(self):
        with self.assertRaisesRegex(ValueError, "area"):
            model = replace(self.model, grain_collisions=dust.Collisions())
            Wind([0., R, 2*R], R, self.net, medium=model)
        g = self.model.dust
        ions, grains = dust.seed(g, self.net, np.array(self.model.cloud_ions))
        with self.assertRaisesRegex(ValueError, "area"):
            dust.collide(g, grains, DT, 1.e24, 100.)
        with self.assertRaisesRegex(ValueError, "area"):
            parcel.follow(self.net, 1.e-10, (1.e6, ions), target=1.e4, limit=DT,
                          grains=(g, grains), sputter=True)


class HotTransport(unittest.TestCase):
    def test_two_outgoing_faces(self):
        n = plasma()
        m = dust.mixture(n, sizes=[2.e-6, 8.e-6], mixing=True, track_area=True)
        x = np.broadcast_to((n.electrons == 0.).astype(float), (3, len(n.weight)))
        ions, grains = dust.seed(m, n, x, np.array([.3, .5, .9]))
        radius = np.array([.58, .73, .98])[:, None]*m.size
        grains = dust.grains(m, grains.mass, radius)
        row = np.concatenate((ions, *grains), axis=-1)

        grid = SimpleNamespace(center=np.arange(3)+.5, edge=np.arange(4))
        p = SimpleNamespace(plasma=n, medium=SimpleNamespace(grains=m),
                            injected=x[0], enrichment=None, reservoir=None)
        flow = np.array([0., -.5, 1., 0.])
        dt = .3
        flux, _ = multifluid._carriers(p, Medium(dust=m), grid, row, np.ones(3), flow, dt)
        # Both faces take grains from the middle cell. The mass per gram
        # varies across it, while the distribution within each bin is fixed.
        face = flux[1:3]/flow[1:3, None]
        _, sent = matter.unpack(n, face, m)
        assert_allclose(sent.mass/grains.mass[1], np.broadcast_to([[.8], [1.2]], sent.mass.shape))
        for a, b in ((sent.area, grains.area), (sent.number, grains.number)):
            assert_allclose(a/b[1], sent.mass/grains.mass[1])

        end = row-dt*np.diff(flux, axis=0)
        assert_allclose(end.sum(0), row.sum(0))
        _, remaining = matter.unpack(n, end, m)
        assert_allclose(dust.radius(m, remaining)[1], radius[1])
        # At fixed number and volume, identical grains have the largest area.
        maximum = np.pi*remaining.number*dust.radius(m, remaining)**2
        self.assertTrue(np.all(remaining.area <= maximum*(1.+1.e-13)))
