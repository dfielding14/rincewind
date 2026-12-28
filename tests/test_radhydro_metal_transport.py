"""Transport of hot-wind metals in ions and comoving grains."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust
from rincewind.clouds import Clouds, Exchange
from rincewind.radhydro import CloudSeed, Medium, Reservoir, Wind, matter, multifluid
from rincewind.radiation.atoms import M_H


def cycle(s, model, cooling):
    return Exchange(grow=1.e-13*s.M, loss=1.e-13*s.M)


class MetalTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net = plasma()
        # A synthetic O II impact rate tests the binding-energy budget.
        cls.oxygen = np.flatnonzero(net.element == 2)
        impact = net.impact.copy()
        impact[:, cls.oxygen[1]] = 1.e-9
        cls.net = net._replace(impact=impact)
        k = np.zeros((1, 2, len(net.photon)))
        cls.grains = dust.mixture(net, sizes=1, cooling=0., optics=dust.Optics([1.e-5], k, k, k))
        cls.reference = net.nuclei*net.atomic_weight*M_H
        ratios = np.array([1., 1., 3., 1., 1., .5])
        cls.scale = ratios/(ratios @ cls.reference)

    def test_smooth_abundances_and_sharp_charge_changes(self):
        net, grains = self.net, self.grains
        neutral = net.electrons == 0.
        sink = [1.e-24, -1.e6, 1.e-12]
        R = 1.e18
        w = Wind(R*np.array([.2, .45, .75, 1., 1.5]), R, net, enrichment={8: 3., 26: .5},
                 medium=Medium(dust=grains, wind_dust=.2, ambient_dust=.6),
                 reservoir=Reservoir(sink, sink, neutral))
        g = w.inputs.grid

        def total(r):
            return 1.+.5*r[:, None]/R*(self.scale-1.)

        mass = np.array([1., 2., 3., 4.])
        f = np.array([.1, .8, .2, .9])[:, None]
        x = (1.-f)*neutral + f*(net.electrons == net.weight)
        material = matter.seed(net, grains, mass[:, None]*x*total(g.center)[:, net.element],
                               np.linspace(.1, .4, len(mass)))
        flow = np.array([-1., -1., 1., 1., -1.])
        args = w.inputs, w.options.medium, g, material, mass
        flux, source = multifluid._carriers(*args, flow, .1)
        face = flux/flow[:, None]
        # Interior donors have a linear total even where each charge has an extremum.
        expected = np.vstack((total(g.center[:1]), total(g.edge[1:-1]), np.ones_like(self.scale)))
        assert_allclose(matter.elements(net, grains, face), expected, rtol=2.e-13)
        assert_allclose(face[-1], matter.seed(net, grains, neutral.astype(float), .6))
        assert_allclose(source, matter.seed(net, grains, x*self.scale[net.element], .2))
        self.assertTrue(np.all(face >= 0.))

        # Near-complete evacuation would overdraw oxygen at the extrapolated face.
        flow[3] = .99*mass[2]/.1
        flux, _ = multifluid._carriers(*args, flow, .1)
        self.assertTrue(np.all(material[2]-.1*flux[3] >= 0.))
        assert_allclose(matter.elements(net, grains, flux) @ self.reference, flow, rtol=2.e-13)

    def test_layer_exchange_and_signed_boundary_budgets(self):
        net = self.net
        R, rate, dt = 1.e18, 1.e20, 1.e9
        clouds = Clouds(1.e17, 1.e6, 1.e29, 8.e9, law=cycle)
        model = Medium(dust=self.grains, clouds=clouds, implicit=True, layers=2, exchange_depth=.1,
                       ambient_dust=.5, wind_dust=.2, cloud_dust=.7)
        halo = [1.7e-24, -1.e7, 2.8e-10]
        neutral = net.electrons == 0.
        w = Wind([.25*R, R, 2*R], R, net, medium=model, self_light=False,
                 mass=rate, power=1.e34, enrichment={8: 3., 26: .5},
                 injected=net.electrons == net.weight, temperature_floor=100.,
                 reservoir=Reservoir(halo, halo, neutral))
        start = w.initial(1., 2.e6, halo[1], ions=neutral,
                          clouds=CloudSeed(1.e-25, [-1.e6, 1.e6], 100.))
        end = w.advance(start, dt)
        q = w.phases(end)
        local = q["elements"]/q["mass"][..., None]
        assert_allclose(local @ self.reference, 1., rtol=2.e-12)
        assert_allclose(local[:, 1], 1., rtol=2.e-12)  # untouched cores
        self.assertGreater(local[0, 2, 2], 1.+1.e-6)
        self.assertLess(local[0, 2, -1], 1.-1.e-6)
        self.assertGreater(end.ions[:, self.oxygen[2]].sum(), 0.)
        assert_allclose(q["nH"], q["density"]*net.nuclei[0]*local[..., 0], rtol=2.e-12)
        assert_allclose(w.profile(end)["nH"], q["nH"][:, 0], rtol=2.e-12)

        supplied = (start.initial[0]+dt*(clouds.mdot+rate*self.scale))*self.reference
        retained = q["elements"].sum((0, 1))*self.reference
        self.assertTrue(np.all(end.element_out[0] > 0.))
        self.assertTrue(np.all(end.element_out[1] < 0.))
        assert_allclose(retained+end.element_out.sum(0), supplied, rtol=2.e-12)
        residual = w.residuals(end)
        assert_allclose(residual["element_mass"]/supplied, 0., atol=2.e-12)
        assert_allclose(residual["energy"]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(residual["dust_mass"]/w.transfers(end)["dust_initial"], 0., atol=2.e-12)
