"""Merger heating and pressure work with complementary phase volumes."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.physics import GAMMA
from rincewind.population import Sectional
from rincewind.radhydro import events


class OccupiedCollisions(unittest.TestCase):
    def test_merger_pressurizes_both_phases_and_compresses_untouched_gas(self):
        # One cloud per parent, with a resident in the product bin
        # in just the outer cell. Counts depend on the full shell volume.
        R, mass, speed, dt = 1.e18, 3.e31, 1.e7, 1.e8

        def pairs(*_):
            kernel = jnp.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
            return 0., (.02/dt)*(4.*np.pi/3.*R**3)*kernel[..., None]*jnp.ones(2)

        pairs.sectional = True
        sizes = Sizes([mass, 2.*mass, 3.*mass], [1., 0., 0.])
        clouds = Clouds(0., 0., sizes, 8.e11, population=pairs, law=CloudTail())
        for efficiency in (0., .6):
            gas = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e25),
                            layers=2, turbulence=Cascade(),
                            internal=rh.CloudTurbulence(2.e5, collision=efficiency))
            w = rh.Wind([0., R, 2.*R], R, rh.hydrogen(), medium=gas)
            g = w.inputs.grid
            seed = rh.CloudSeed(mass*np.array([[1., 1.], [2., 2.], [0., 3.]])/g.volume,
                                [[-speed], [speed], [0.]], 1.e4)
            start = w.initial(1., 1.e6, ions=[0., 1.], clouds=seed, eddies=(4.e6, R/5))
            step = jax.jit(lambda u, e, t: events.coupled(g, u, e, gas, None, None,
                                                           0., t, 0., sort=True))
            B, extra, loss, peak, _ = step(start.U, start.medium, dt)
            end = start._replace(U=B, medium=extra)
            self.assertLess(peak, .05)
            b = w.transfers(end)
            x = .02*g.volume[0]/g.volume
            count = .5*x*(1.+(1.-x)**2)
            energy = count*4./3.*mass*speed**2
            assert_allclose(b["mergers"], count.sum(), rtol=1.e-13)
            assert_allclose(loss, (1.-efficiency)*energy.sum(), rtol=1.e-13)
            assert_allclose(b["internal_collision"], efficiency*energy.sum(), rtol=1.e-13)
            self.assertGreater(b["projection_loss"], 0.)
            before, after = w.profile(start), w.profile(end)
            ratio = 1.+(GAMMA-1.)*efficiency*energy/(before["total_pressure"]*g.volume)
            self.assertGreaterEqual(float(peak)+2.e-15, (ratio-1.).max())
            for key, power in (("total_pressure", 1.), ("density", .6), ("k", .4)):
                assert_allclose(after[key]/before[key], ratio**power, rtol=2.e-13)
            a, z = w.phases(start), w.phases(end)
            # The pure product in cell 0 receives motions alone. Its
            # thermal gas retains the same adiabat as both parents.
            assert_allclose(z["temperature"][0, -1]/a["temperature"][0, 1],
                            (z["density"][0, -1]/a["density"][0, 1])**(GAMMA-1.), rtol=2.e-12)
            assert_allclose((z["mass"]/z["density"]).sum(1), g.volume, rtol=1.e-13)
            assert_allclose(extra.retained_mass, extra.cold[..., 0], rtol=1.e-13)
            residual = w.residuals(end)
            assert_allclose((residual["energy"]+loss)/start.initial[2], 0., atol=2.e-14)
            for key in ("turbulent_energy", "internal_energy"):
                assert_allclose(residual[key]/start.initial[2], 0., atol=2.e-14)
            if efficiency:
                # For this constant pair kernel dN/dt is proportional
                # to -N². The number of products formed is x/(1+x).
                exact = 1.+(ratio-1.)*x/((1.+x)*count)
                B, extra, *_ = step(start.U, start.medium, .5*dt)
                B, extra, *_ = step(B, extra, .5*dt)
                fine = w.profile(start._replace(U=B, medium=extra))["total_pressure"]
                error = abs(fine/before["total_pressure"]-exact)
                self.assertLess(error.max(), .26*abs(ratio-exact).max())

    def test_growing_illuminated_clouds_merge_in_moving_cells(self):
        R = 3.e18
        sizes = Sizes([1.e28, 2.e28], [.5, .5])
        pairs = Sectional(stick_probability=1., turbulent_speed=1.e6, fragment_efficiency=.05)
        law = CloudTail(cooling_fraction=.98, dispersal=1., bow_shock=True, overlap="head")
        clouds = Clouds(1.e18, 1.e6, sizes, 8.e11, population=pairs, law=law)
        gas = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e25),
                        layers=2, exchange_depth=.2, skin_heat=.1, implicit=True,
                        internal=rh.CloudTurbulence(1.e5, capture=.1, collision=.5),
                        interface_light="path", slip_heat=1.)
        w = rh.Wind(np.linspace(0., 2.*R, 7), R, rh.hydrogen(), medium=gas,
                    material_face=4, photons=1.e43)
        start = w.initial(1., 1.e6, 3.e7, ions=[0., 1.],
                          clouds=rh.CloudSeed(1.e-23, [[1.e6], [5.e6]], 1.e4))
        s = w.advance(start, 1.e7)
        self.assertGreater(w.grid(s).edge[4], w.grid(start).edge[4])
        a = w.phases(s)
        assert_allclose((a["mass"]/a["density"]).sum(1), w.grid(s).volume, rtol=1.e-13)
        self.assertTrue(np.all(a["cloud_retained_mass"] <= s.medium.cold[..., 0]))
        b = w.transfers(s)
        for key in ("mergers", "splits", "internal_collision", "internal_capture", "projection_loss"):
            self.assertGreater(b[key], 0.)
        r = w.residuals(s)
        for i, key in enumerate(("mass", "momentum", "energy")):
            assert_allclose(r[key]/start.initial[i], 0., atol=2.e-12)
        assert_allclose(r["wind"]/start.initial[0], 0., atol=2.e-12)
        assert_allclose(r["internal_energy"]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/s.photons.sum(), 0., atol=2.e-12)
