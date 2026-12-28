"""Physical merger energy and numerical projection in radiating winds."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.physics import GAMMA
from rincewind.population import Sectional
from rincewind.radhydro import buoyancy, events, interface, matter


def pairs(s, model, cooling):
    """Only the small and middle classes collide."""
    kernel = jnp.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
    return 0., kernel[..., None]*s.volume*1.e-10


pairs.sectional = True


class CloudCollisions(unittest.TestCase):
    radius = 1.e18
    mass = 1.e28
    speed = 1.e6

    def wind(self, model, net=None):
        return rh.Wind([0., self.radius, 2.*self.radius], self.radius,
                       rh.hydrogen() if net is None else net, medium=model)

    def test_bounds(self):
        for value in (-.01, 1.01, np.nan):
            with self.assertRaisesRegex(ValueError, "Collision"):
                rh.CloudTurbulence(collision=value)
        with self.assertRaisesRegex(ValueError, "sectional"):
            rh.Medium(clouds=Clouds(0., 0., 1., 1.), internal=rh.CloudTurbulence(collision=.5))

    def test_stir_only_the_two_parents(self):
        self.check_pair(response=None)

    def test_stir_at_fixed_volume(self):
        self.check_pair(response=1./3.)

    def test_new_product_splits_in_second_stage(self):
        m, v, dt = self.mass, self.speed, 1.e8

        def reactions(s, model, cooling):
            _, kernel = pairs(s, model, cooling)
            return jnp.zeros_like(s.N).at[2].set(.05/dt), kernel

        reactions.sectional = True
        sizes = Sizes([m, 2.*m, 3.*m], [1., 0., 0.])
        clouds = Clouds(0., 0., sizes, 8.e11, population=reactions)
        model = rh.Medium(clouds=clouds, layers=2, response=1./3.,
                          internal=rh.CloudTurbulence(collision=1.))
        w = self.wind(model)
        g = w.inputs.grid
        density = np.array([m, 2.*m, 0.])[:, None]/g.volume
        s = w.initial(1., 1.e6, clouds=rh.CloudSeed(density, [[-v], [v], [0.]]))
        step = jax.jit(lambda u, e: events.advance(g, u, e, model, None, None, 0., dt, 0., sort=True))
        after, lost, _, _ = step(s.U, s.medium)
        t = w.transfers(s._replace(medium=after))
        # First stage forms .01 products per cell. Five percent split
        # into daughters of mass 1.5m. The RK average halves their weight.
        source = 4./3.*m*v**2*np.array(model.layers)
        assert_allclose(after.cloud_K[1, 0], .5*.01*.05*source, rtol=1.e-14)
        assert_allclose(after.cloud_K.sum(), t["internal_collision"], rtol=1.e-14)
        assert_allclose(after.cloud_V.sum(), s.medium.cloud_V.sum(), rtol=1.e-14)
        self.assertEqual(lost, 0.)

    def test_projection_and_unresolved_encounters_cannot_drive(self):
        m, v, dt = self.mass, self.speed, 1.e8
        # Both streams fall in the lower velocity interval. Once pooled,
        # they have zero resolved drift, but can still undergo mergers.
        sizes = Sizes([m], [1.]).resolve_velocity([1.5*v])
        events_law = Sectional(stick_probability=1., turbulent_speed=v)
        clouds = Clouds(0., 0., sizes, 8.e11, population=events_law, law="cloud-tail")
        model = rh.Medium(clouds=clouds, response=1./3., layers=2,
                          internal=rh.CloudTurbulence((1.e5, 2.e5), collision=1.))
        w = self.wind(model)
        g = w.inputs.grid
        seeds = rh.CloudSeed(m/g.volume, [[-v], [v]], pressure_ratio=[[3.], [2.]])
        s = w.initial(1., 1.e6, clouds=seeds)
        step = jax.jit(lambda u, e: events.advance(g, u, e, model, None, None, 0., dt, 0., sort=True))
        after, lost, _, _ = step(s.U, s.medium)
        t = w.transfers(s._replace(medium=after))
        self.assertGreater(t["mergers"], 0.)
        assert_allclose(t["projection_loss"], 2.*m*v**2, rtol=1.e-14)
        assert_array_equal([lost, t["internal_collision"], t["internal_work"]], 0.)
        assert_allclose(after.cloud_K[0], s.medium.cloud_K.sum(0), rtol=1.e-14)
        assert_allclose(after.cloud_V[0], s.medium.cloud_V.sum(0), rtol=1.e-14)
        assert_array_equal(after.cold[1], 0.)
        volume = s.medium.cloud_V.sum((0, 2))

        def meetings(N):
            R = np.cbrt(3.*volume/(4.*np.pi*N))
            return .5*N**2*np.pi*(2.*R)**2*v*dt/g.volume

        n1 = meetings(2.)
        assert_allclose(t["mergers"], .5*(n1+meetings(2.-n1)).sum(), rtol=1.e-14)
        bad = s.medium._replace(retained_mass=s.medium.retained_mass.at[0].set(-.1*m))
        self.assertFalse(np.isfinite(step(s.U, bad)[2]))

    def check_pair(self, response):
        m, v = self.mass, self.speed
        sizes = Sizes([m, 2.*m, 3.*m], [1., 0., 0.])
        clouds = Clouds(0., 0., sizes, 8.e11, population=pairs, law="cloud-tail")
        model = rh.Medium(clouds=clouds, layers=2, exchange_depth=.25, response=response,
                          internal=rh.CloudTurbulence((4.e5, 5.e5, 6.e5), collision=.6))
        w = self.wind(model)
        g = w.inputs.grid
        # One cloud per bin and cell. The third cloud has very different
        # temperatures in the two cells. Neither can affect collision work.
        density = np.array(sizes.masses)[:, None]/g.volume
        seed = rh.CloudSeed(density, [[-v], [v], [4.*v]],
                            [[1.e3, 1.e3], [2.e3, 2.e3], [1.e2, 1.e5]])
        if response:
            seed = replace(seed, pressure_ratio=[[.5], [2.], [3.]])
        s = w.initial(1., 1.e6, clouds=seed)
        step = jax.jit(lambda u, e: events.advance(g, u, e, model, None, None,
                                                    0., 1.e8, 0., sort=True))
        after, lost, peak, _ = step(s.U, s.medium)
        t = w.transfers(s._replace(medium=after))
        self.assertLess(peak, .1)
        count = t["mergers"]/2.
        self.assertGreater(count, 0.)
        cost = 4./3.*m*v**2
        gained = model.internal.collision*cost
        assert_allclose(lost, 2.*count*(cost-gained), rtol=1.e-14)
        assert_allclose(t["internal_collision"], 2.*count*gained, rtol=1.e-14)
        # Product speed v/3, resident speed 4v. Pooling costs additional
        # kinetic energy that cannot drive internal motions.
        projection = .5*(3.*m*count/(1.+count))*(4.*v-v/3.)**2
        assert_allclose(t["projection_loss"], 2.*projection, rtol=1.e-14)
        H = matter.layers(s.medium.cold[:2, 0, 5:], model.layers)[..., -1].sum(0)
        K = s.medium.cloud_K[:2, 0].sum(0)
        if response:
            K1 = K+gained*np.array(model.layers)
            assert_allclose(t["internal_work"], 0.)
            V = s.medium.cloud_V
            assert_allclose(after.cloud_V[2], V[2]+count*V[:2].sum(0), rtol=2.e-14)
            E = matter.layers(after.cold[..., 5:], model.layers)[..., -1].sum(-1)/GAMMA
            cost = buoyancy.pressure(g, s.U)*after.cloud_V.sum(-1)
            assert_allclose(matter.enthalpy(g, after.cold), E+cost, rtol=2.e-14)
        else:
            H1 = H+gained*np.array(model.layers)
            K1 = H1/GAMMA-(H/GAMMA-K)*(H/H1)**(GAMMA-1.)
            assert_allclose(t["internal_work"], 2.*count*((K1-K).sum()-gained), rtol=1.e-13)
        assert_allclose(after.cloud_K[2], s.medium.cloud_K[2]+count*K1, rtol=2.e-14)
        assert_allclose(after.retained_mass, after.cold[..., 0], rtol=1.e-14)
        assert_allclose(after.cold[..., 2].sum()+lost+t["projection_loss"],
                        s.medium.cold[..., 2].sum(), rtol=1.e-14)

    def test_settle_before_survivor_changes_bin(self):
        net = rh.hydrogen([13.6, 55., 500.])
        net.bands[:] = net.power[..., None]*np.array([.3, .1])/net.photon
        sizes = Sizes([self.mass], [1.]).resolve_velocity([.1])
        clouds = Clouds(0., 0., sizes, 8.e11, law=CloudTail(cooling_fraction=.98))
        model = rh.Medium(clouds=clouds, layers=2, skin_heat=.4, exchange_depth=.25, source_fraction=.25,
                          internal=rh.CloudTurbulence(2.e5, capture=.7), slip_heat=1.,
                          implicit=True, interface_light="path")
        w = self.wind(model, net)
        s = w.initial(1., 1.e6, 1.e7, ions=[0., 1.],
                      clouds=rh.CloudSeed(1.e-25, [[0.], [1.e3]]))
        # The fast stream dissolves. The slow one survives, accelerates
        # and enters the fast bin with its own stirring and skin heat.
        start = s.medium._replace(cold=s.medium.cold.at[1, :, 4].multiply(110.))
        step = jax.jit(interface.exchange, static_argnames="opt")
        dt = 1.e7
        reserve = jnp.tile(jnp.array([0., 1., 0., 2., 0.])*1.e32, (2, 1))

        def solve(model):
            opt = replace(w.options, medium=model)
            return step(w.inputs, opt, w.grid(s), s.U, s.ions, start, 0., dt, reserve)

        _, _, fixed, prompt, _, heat = solve(model)
        sorted_model = replace(model, clouds=replace(clouds, population=Sectional()))
        _, _, sorted_state, lost, _, moved = solve(sorted_model)
        assert_array_equal(sorted_state.cold[0], 0.)
        assert_array_equal(fixed.cold[1], 0.)
        assert_allclose(sorted_state.cold[1], fixed.cold[0], rtol=2.e-13)
        assert_allclose(sorted_state.cloud_K[1], fixed.cloud_K[0], rtol=2.e-13)
        assert_allclose(sorted_state.interface, fixed.interface, rtol=2.e-13)
        assert_allclose(lost, prompt, rtol=2.e-13)
        assert_allclose(sorted_state.interface.sum(0)*dt*net.photon/lost, [.3, .1])
        self.assertGreater(w.transfers(s._replace(medium=sorted_state))["internal_capture"], 0.)
        self.assertGreater(moved[:, -1].sum(), 0.)
        assert_allclose(moved[:, 3:], heat[:, 1:3], rtol=2.e-13)
        assert_array_equal(moved[:, 1:3], 0.)
        assert_array_equal(moved[:, 0], reserve[:, 3])

    def test_dusty_lobe(self):
        # Synthetic transition rates with an emitting, ionizing hydrogen
        # channel. The other elements can move between grains and gas.
        net = plasma()
        impact, alpha = net.impact.copy(), net.alpha.copy()
        impact[:, 0], alpha[:, 1] = 1.e-13, 1.e-13
        net = net._replace(impact=impact, alpha=alpha)
        net.sigma[0, 1] = 2.e-18
        net.power[:, :2] = 1.e-23
        net.bands[:, :2, 1] = .2*net.power[:, :2]/net.photon[1]
        k = np.full((1, 2, len(net.photon)), 5.e4)
        optics = dust.Optics(np.array([1.e-5]), k, k, .1*k)
        grains = dust.mixture(net, sizes=2, optics=optics, mixing=True)
        R = 3.e18
        sizes = Sizes([5.e28, 1.e29, 2.e29], [0., 1., 0.])
        sizes = sizes.resolve_velocity([2.e6], launch=1.e6)
        clouds = Clouds(1.e18, 1.e6, sizes, 8.e11, law=CloudTail(cooling_fraction=.98),
                        population=Sectional(fragment_efficiency=.2, stick_probability=.5))
        model = rh.Medium(clouds=clouds, layers=2, exchange_depth=.25, skin_heat=.1,
                          slip_heat=1., implicit=True, interface_light="path",
                          response=1./3., source_fraction=.25,
                          internal=rh.CloudTurbulence(2.e5, collision=.3, capture=.7),
                          turbulence=Cascade(.1, R/10., separate_wakes=True), wake=Wake(),
                          dust=grains, ambient_dust=.5)
        w = rh.Wind([0., R, 2.*R], R, net, medium=model, mass=1.e19, power=1.e34,
                    photons=1.e41, geometry=Flared(R, 2.*R, 1.), tube=3, max_step=1.e8)
        # Slow middle-size and fast large clouds are initially present.
        density = np.zeros((6, 1))
        density[[2, 5]] = 1.e-25
        seeds = rh.CloudSeed(density, [[1.e6], [3.e6]]*3, temperature=5000.,
                             pressure_ratio=[[.8], [1.2]]*3)
        start = w.initial(.2, 2.e6, 1.e7, clouds=seeds)
        end = w.advance(start, 1.e9, limit=64)
        q, t = w.phases(end), w.transfers(end)
        for key in ("splits", "mergers", "growth", "shedding", "internal_capture",
                    "internal_collision", "internal_decay", "skin_heat", "wake", "dust_absorbed"):
            self.assertGreater(t[key], 0., key)
        assert_allclose(t["internal_collision"]/t["collision_loss"], .3/.7)
        self.assertGreater(end.medium.interface.sum(), 0.)
        self.assertGreater(end.medium.retained_mass[0].sum(), 0.)
        self.assertTrue(np.all(end.medium.retained_mass <= end.medium.cold[..., 0]))
        self.assertTrue(np.all(q["temperature"][q["mass"] > 0.] > 0.))
        assert_allclose(q["elements"], np.broadcast_to(q["mass"][..., None], q["elements"].shape),
                        rtol=2.e-12)
        r = w.residuals(end)
        scale = np.abs(start.initial)+np.abs(end.source)
        for i, key in enumerate(("mass", "momentum", "energy", "wind")):
            assert_allclose(r[key]/scale[i], 0., atol=2.e-12)
        assert_allclose(r["dust_mass"]/t["dust_initial"], 0., atol=2.e-12)
        assert_allclose(r["internal_energy"]/t["internal_seed"], 0., atol=2.e-12)
        assert_allclose(r["turbulent_energy"]/scale[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/(1.+end.photons.sum(0)), 0., atol=2.e-12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"state.npz"
            w.save(end, path)
            restored = w.resume(path)
        for key in ("cold", "cloud_K", "cloud_V", "retained_mass", "totals", "interface"):
            assert_array_equal(getattr(restored.medium, key), getattr(end.medium, key))
