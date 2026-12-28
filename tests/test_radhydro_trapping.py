"""Line loss, grain heating and energy closure in pressure-confined clouds."""

from dataclasses import replace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind import dust
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared
from rincewind.radhydro import CloudSeed, CloudTurbulence, Medium, StrippedGas, Wind
from rincewind.radhydro import charge, cii, fine, matter, plasma, trapping
from rincewind.radiation.atoms import K_B, M_H
from rincewind.radiation.clouds import sphere_weights
from test_radhydro_fine import example
from test_radhydro_stiff import react


class LineCooling(unittest.TestCase):
    def test_detached_gas_radiates_in_an_expanding_lobe(self):
        rates, powers, data = example()
        rates["sigma"][0] = 1.e-18
        net = plasma(rates, powers, fine_structure=data)
        x = np.zeros(len(net.weight))
        x[[0, 2, 6]] = 1.
        R = 3.e19
        clouds = Clouds(0., 0., Sizes([1.e34, 1.e32], [1., 0.]), 1.e10, f_cool=.2)
        gas = Medium(clouds=clouds, internal=CloudTurbulence(1.e5), cloud_ions=tuple(x),
                     dust=dust.mixture(net, sizes=1), implicit=True, line_width=1.e5,
                     turbulence=Cascade(.1, R/4, separate_wakes=True, mixing=.2, flux_memory=True),
                     stripped=StrippedGas(support=.2, stirring=.5))
        w = Wind(np.linspace(0., 3*R, 7), R, net, medium=gas,
                 geometry=Flared(R, 5*R, omega=np.pi), tube=4, photons=1.e44)
        seed = CloudSeed([[1.e-25], [0.]], temperature=100.)
        s = w.initial(10., 1.e4, velocity=1.e6, ions=x, clouds=seed)
        end = w.advance(s, 1.e9)
        phase = w.phases(end)
        self.assertGreater(phase["line_escaped"][:, 2].sum(), 0.)
        self.assertGreater(phase["line_destroyed"][:, 2].sum(), 0.)
        self.assertGreater(w.transfers(end)["parcel_stirring"].sum(), 0.)
        r = w.residuals(end)
        assert_allclose(r["energy"]/s.initial[2], 0., atol=1.e-12)
        assert_allclose(r["photons"]/end.photons.sum(), 0., atol=1.e-12)
        assert_allclose(r["dust_mass"]/w.transfers(end)["dust_initial"].sum(), 0., atol=1.e-12)

    def test_uniform_sphere(self):
        rates, powers, data = example()
        net = plasma(rates, powers, fine_structure=data)
        T = np.full(20, 155.)
        at = charge.interval(net.logT, T)
        n = np.tile([2., 1.e4, 0.], (len(T), 1))
        column = np.geomspace(1.e12, 1.e21, len(T))
        width = np.sqrt(1.e10+K_B*T/(12.*M_H))
        args = (net.fine_structure, T, at, n)
        calc = jax.jit(trapping.radiation)
        transparent = calc(*args, 0.*column[:, None], width[:, None])
        assert_allclose(transparent.escaped, fine.radiation(*args)[0])
        assert_allclose(transparent.destroyed, 0.)
        trapped = calc(*args, column[:, None], width[:, None])
        down = n @ data['k'][0, 0, 0]
        sphere = cii.emission(T, down, column=column, sigma=1.e5)
        assert_allclose(trapped.escaped[:, 0, 0], sphere.power, rtol=4.e-4)
        assert_allclose(trapped.depth[:, 0, 0], sphere.tau, rtol=4.e-4)

    def test_dusty_transfer(self):
        depth = np.r_[-.15, 0., np.geomspace(1.e-3, 1.e5, 24)]
        dust_depth = np.array([0., .002, .5, 4., 50.])
        total, slope, ratio = trapping.transfer(depth[:, None], dust_depth)
        v, w = np.polynomial.legendre.leggauss(120)
        phi = np.exp(-(4.*(1.+v))**2)
        w *= phi/(w @ phi)
        tau = depth[:, None, None]*phi + dust_depth[:, None]
        escape, path = sphere_weights(tau)
        assert_allclose(total/(1.+ratio), escape @ w, rtol=.001)
        assert_allclose(total*ratio/(1.+ratio), dust_depth*(path @ w), rtol=.001)
        self.assertTrue(np.all(slope < 0.))
        assert_allclose(total[1], 1.)

    def test_three_levels(self):
        rates, powers, data = example()
        data.update(A=[[1.e-4, 1.e-10, 2.e-5]], g=[[.6, .2, 1./3.]],
                    dE=K_B*np.array([[225., 325., 100.]]))
        data["k"][:, 0, :, 1] = [1.e-10, 3.e-11, 2.e-10]
        net = plasma(rates, powers, fine_structure=data)
        T = np.geomspace(50., 1.e3, 16)
        n = np.outer(np.geomspace(1.e6, 100., 16), [1.e-4, 1., .1])
        args = net.fine_structure, T, charge.interval(net.logT, T), n
        result = trapping.radiation(*args, np.full((len(T), 1), 1.e20), 1.e5, dust=.5)
        up, down, _ = fine.collisions(*args)
        p = result.levels
        loss = result.escaped+result.destroyed
        flow = up*p[..., (0, 0, 1)]-down*p[..., (1, 2, 2)]
        assert_allclose((flow*data["dE"]).sum(-1), loss.sum(-1), rtol=1.e-9)
        assert_allclose(p.sum(-1), 1.)
        self.assertTrue(np.all(p >= 0.))
        self.assertTrue(np.all(result.destroyed > 0.))

    def test_energy_routes(self):
        rates, powers, data = example()
        net = plasma(rates, powers, fine_structure=data)
        x = np.zeros(12)
        x[[0, 2, 6]] = 1.
        k = np.zeros((1, 1, 1))
        grain = dust.mixture(net, sizes=1, optics=dust.Optics([1.e-5], k, k, k),
                             cooling=0., pe=0., sticking=0., sputter=0., ir_kappa=200.)
        model = Medium(clouds=Clouds(0., 0., 1.e38, 1.e12), dust=grain,
                       cloud_ions=tuple(x), implicit=True, line_width=1.e5, cloud_floor=100.)
        w = Wind([0., 1.e20, 2.e20], 1.e20, net, medium=model)
        s = w.initial(10., 1.e4, ions=net.electrons == 0.,
                      clouds=CloudSeed(1.e-24, temperature=100.))
        end, error, valid = react(w.inputs, w.options, s, 1.e9)
        self.assertTrue(valid and error <= w.options.field_tol)
        budget = w.transfers(end)
        phase = w.phases(end)
        assert_allclose(1.e9*phase['line_destroyed'].sum(), budget['infrared'])
        assert_allclose(1.e9*phase['line_escaped'].sum(), end.energy[0]-budget['infrared'])
        self.assertTrue(np.all(phase['line_depth'][:, 1, 0, 0] > 1.))
        assert_allclose(phase['line_continuum'][:, 0], 0.)
        self.assertGreater(budget['infrared'], .01*end.energy[0])
        self.assertGreater(end.energy[0], budget['infrared'])
        assert_allclose(budget['dust_heat'], -budget['infrared'])
        assert_allclose(end.energy[0], end.floor_heat, rtol=1.e-7)
        assert_allclose(end.photons, 0.)
        assert_allclose(w.residuals(end)['energy']/s.initial[2], 0., atol=1.e-13)
        # A single layer always uses the original uniform-sphere solver.
        model = replace(model, line_samples=(2, 8))
        check = Wind([0., 1.e20, 2.e20], 1.e20, net, medium=model).phases(end)
        for key in ("line_depth", "line_escaped", "line_destroyed"):
            np.testing.assert_array_equal(phase[key], check[key])

    def test_layers_and_cie(self):
        c = Clouds(0., 0., 1.e38, 1.e12)
        with self.assertRaisesRegex(ValueError, 'single-layer'):
            Medium(clouds=c, layers=3, line_width=1.e5)
        for invalid in ((1, 12), (4, 1), (2.5, 12), 4):
            with self.assertRaisesRegex(ValueError, 'line_samples'):
                Medium(clouds=c, line_width=1.e5, line_samples=invalid)
        rates, powers, data = example()
        net = plasma(rates, powers, fine_structure=data)
        with self.assertRaisesRegex(ValueError, 'ground terms'):
            Wind([0., 1., 2.], 1., net, medium=Medium(clouds=c, line_width=0.), mode='cie')

    def test_skin_warms_core(self):
        rates, powers, data = example()
        net = plasma(rates, powers, fine_structure=data)
        x = np.zeros(len(net.weight))
        x[[0, 2, 6]] = 1.
        grains = dust.mixture(net, sizes=1, cooling=0., pe=0., sticking=0., sputter=0.)
        model = Medium(clouds=Clouds(0., 0., 1.e38, 1.e12), dust=grains, cloud_ions=tuple(x),
                       layers=(.5, .5), line_width=1.e5, line_samples=(3, 16), implicit=True)
        w = Wind([0., 1.e20, 2.e20], 1.e20, net, medium=model)
        s = w.initial(500., 1.e4, ions=net.electrons == 0.,
                      clouds=CloudSeed(1.e-22, temperature=150.))
        # Redistribute enthalpy at fixed total energy. Core 50 K, skin 250 K.
        C = s.medium.cold
        layer = matter.layers(C[..., 5:], model.layers)
        layer = layer.at[..., -1].multiply(np.array([1., 5.])/3.)
        C = C.at[..., 5:].set(layer.reshape(C[..., 5:].shape))
        s = s._replace(medium=s.medium._replace(cold=C))
        dt = 1.e9
        end, error, valid = react(w.inputs, w.options, s, dt)
        self.assertTrue(valid and error <= w.options.field_tol)
        p = w.phases(end)
        gas = p["line_cooling"].sum((2, 3))
        self.assertLess(gas[0, 1], 0.)
        self.assertGreater(p["temperature"][0, 1], 50.)
        self.assertLess(p["temperature"][0, 2], 250.)
        final = matter.layers(end.medium.cold[..., 5:], model.layers)
        assert_allclose((layer-final)[0, :, :, -1], dt*gas[:, 1:], rtol=2.e-6)
        ir = w.transfers(end)["infrared"]
        self.assertGreater(ir, 0.)
        assert_allclose(ir, dt*p["line_destroyed"].sum(), rtol=2.e-6)
        assert_allclose(end.energy[0]-ir, dt*p["line_escaped"].sum(), rtol=2.e-6)
        assert_allclose(w.residuals(end)["energy"]/s.initial[2], 0., atol=1.e-13)

    def test_cooling_and_compression(self):
        rates, powers, data = example()
        powers[:, 6] += 1.e-19     # separate emission in the 20 eV photon group
        net = plasma(rates, powers, fine_structure=data)
        x = np.zeros(12)
        x[[0, 2, 6]] = 1.
        model = Medium(clouds=Clouds(0., 0., 1.e38, 1.e12), cloud_ions=tuple(x),
                       implicit=True, internal=CloudTurbulence(1.e5), line_width=0.)
        w = Wind([0., 1.e20, 2.e20], 1.e20, net, medium=model)
        s = w.initial(10., 1.e4, ions=net.electrons == 0.,
                      clouds=CloudSeed(1.e-24, temperature=100.))
        end, error, valid = react(w.inputs, w.options, s, 1.e9)
        self.assertTrue(valid and error <= w.options.field_tol)
        phase = w.phases(end)
        self.assertLess(phase['temperature'][0, 1], 99.)
        self.assertGreater(phase['cloud_dispersion'][0, 0], 1.e5)
        band = end.photons[3] @ net.photon
        self.assertGreater(band, 0.)
        assert_allclose(end.energy[0]-band, 1.e9*phase['line_escaped'].sum(), rtol=1.e-5)
        assert_allclose(w.residuals(end)['energy']/s.initial[2], 0., atol=1.e-13)

    def test_reject_strong_inversion(self):
        rates, powers, data = example()
        # Pump level 2 while level 1 can rapidly decay to ground.
        data.update(A=[[1.e-3, 1.e-10, 1.e-6]], g=[[1., 1., 1.]],
                    dE=K_B*np.array([[100., 101., 1.]]))
        data['k'][:] = 0.
        data['k'][:, 0, 1, 0] = 1.e-6
        net = plasma(rates, powers, fine_structure=data)
        T = np.array([300.])
        result = trapping.radiation(net.fine_structure, T, charge.interval(net.logT, T),
                                    np.array([[1., 0., 0.]]), np.array([[5.e14]]), 1.e5)
        self.assertLess(result.depth[0, 0, 2], -1.)
        self.assertTrue(np.all(np.isnan(result.escaped)))
