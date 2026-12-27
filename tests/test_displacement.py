"""Complementary phase volumes and an effective velocity stress."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import cloud_sources, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Exchange, Sizes
from rincewind.feedback import Wake
from rincewind.geometry import Tabulated
from rincewind.physics import GAMMA
from rincewind.radhydro import buoyancy, gas, interface, internal, multifluid, occupied, stripped
from rincewind.radiation.atoms import K_B


class LocalTests(unittest.TestCase):
    def setUp(self):
        clouds = Clouds(0., 0., Sizes([1., .3], [1., 0.]), 1., f_mix=0., f_cool=1.)
        self.model = rh.Medium(clouds=clouds, displacement=rh.Displacement(.2),
                               stripped=rh.StrippedGas(dispersal=0., recovery=0.))
        self.g = gas.grid([0., 1., 2.], 1.)
        V = self.g.volume[:, None]
        C = jnp.array([[[1., 0., 2.5, 0., 1., 2.5]], [[0.]*6]])*V
        U, _ = occupied.release(self.g, jnp.array([1., 10., 200., 1.])*V, C)
        self.s = stripped.State(U, jnp.zeros((2, 0)), C, jnp.zeros((2, 2)), None)
        self.P = buoyancy.pressure(self.g, occupied.full(self.g, U, C, True))

    def test_require_physical_viscosity(self):
        for nu in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                rh.Displacement(nu)
        memory = Cascade(.1, 1., mixing=.2, flux_memory=True)
        for settings in (dict(displacement=True), dict(displacement=self.model.displacement, turbulence=memory),
                         dict(displacement=self.model.displacement, response=1./3.)):
            with self.assertRaises(ValueError):
                rh.Medium(clouds=self.model.clouds, **settings)

    def test_relabeling_preserves_intrinsic_density_and_pressure(self):
        g, s = self.g, self.s
        new, book, _, _ = stripped.transfer(g, self.model, s, .2)
        U, extra = multifluid.compress(g, new.hot, new, self.P, self.model)
        hot, E = occupied.intrinsic(g, U, extra.cold, True)
        assert_allclose(buoyancy.pressure(hot, E), self.P)
        assert_allclose(E[:, 0]/hot.volume, 1.)
        self.assertTrue(np.all(book.entrained[0] > .04*s.hot[:, 0]))
        tail = extra.cold[1]
        assert_allclose(tail[:, -1]/tail[:, 0], 250.)
        assert_allclose(U+extra.cold[..., :4].sum(0), s.hot+s.cold[..., :4].sum(0))

    def test_heating_one_phase_preserves_the_other_adiabat(self):
        g, s = self.g, self.s
        heat = 150.*g.volume
        cold = internal.shift(s.cold, jnp.array([1., 0.])[:, None, None]*heat[:, None], (1.,))
        U, new = multifluid.compress(g, s.hot, s._replace(cold=cold), self.P, self.model, initial=s)
        hot, E = occupied.intrinsic(g, U, new.cold, True)
        assert_allclose(buoyancy.pressure(hot, E), 2.*self.P)
        assert_allclose(E[:, 0]/hot.volume, 2.**(1./GAMMA))
        U, new = multifluid.compress(g, s.hot.at[:, 2].add(heat), s, self.P, self.model)
        U, back = multifluid.compress(g, U.at[:, 2].add(-heat), new, 2.*self.P, self.model)
        assert_allclose(U, s.hot, rtol=1.e-14)
        assert_allclose(back.cold, s.cold, rtol=1.e-14)

    def test_floor_heat_is_computed_at_the_final_pressure(self):
        heat = jnp.array([[2., .5], [2., .5]])
        K = jnp.array([[0., .1], [0., .1]])
        Q = jnp.array([[-.4, -.3], [-1., 0.]])
        target = jnp.array([[0., .4], [1.8, 0.]])
        cost = occupied.floor(heat, K, Q, target)
        H = heat.at[:, 0].multiply(GAMMA)+GAMMA*K
        p = 1.+GAMMA*(Q+cost).sum(1, keepdims=True)/H.sum(1, keepdims=True)
        z, mean = occupied.factors(p)
        end = z*H+mean*(Q+cost)
        thermal = end-GAMMA*K*(p*H/end)**(GAMMA-1.)
        assert_allclose(thermal[0, 1], .4, rtol=1.e-14)
        assert_allclose(thermal[1, 0]/GAMMA, 1.8, rtol=1.e-14)
        assert_array_equal(cost > 0., target > 0.)

    def test_nearby_enthalpies_do_not_stop_pure_condensation(self):
        # Growth at h_c close to h_h changes the pressure very little.
        # Both specific enthalpies scale with the same pressure power.
        theta, dm = 99.999, .01
        c = Clouds(0., 0., 1., theta, law=lambda *args: Exchange(dm))
        M = .25*100./theta
        C = jnp.array([[M, 0., 62.5, 0., M]])
        E = jnp.array([[1., 0., 150., 1.]])
        _, _, b, _ = cloud_sources.exchange_cells(
            E, C, jnp.array([1.]), jnp.zeros(1), 1., c,
            temperature=jnp.array([theta]), cell_volume=jnp.array([1.25]))
        assert_allclose(b.grow, dm)
        change = -.8*dm*(1.-theta/100.)
        expected = -187.5*np.expm1(GAMMA*np.log1p(change))
        assert_allclose(b.radiation, expected, rtol=1.e-7)

    def test_terminal_merger_heats_the_stream_and_compresses_the_gas(self):
        g, V = self.g, self.g.volume[:, None]
        model = replace(self.model, clouds=replace(self.model.clouds, f_turb=0.))
        C = jnp.array([[[1., 0., 2.5, 0., 101., 2.5]],
                       [[1., 100., 5002.5, 0., 1./.3, 2.5]]])*V
        U, _ = occupied.release(g, jnp.array([1., 10., 200., 1.])*V, C)
        end, _, _, _ = stripped.transfer(g, model, self.s._replace(hot=U, cold=C), .01)
        B, end = multifluid.compress(g, end.hot, end, self.P, model)
        hot, E = occupied.intrinsic(g, B, end.cold, True)
        ratio = 1.+.25*100.**2/150.
        assert_allclose(hot.volume/g.volume, .98*ratio**(-1./GAMMA))
        assert_allclose(buoyancy.pressure(hot, E), ratio*self.P)
        assert_allclose(B+end.cold[..., :4].sum(0), U+C[..., :4].sum(0))

    def test_terminal_merger_shares_heat_among_two_mixtures(self):
        g, V = self.g, self.g.volume[:, None]
        groups = rh.MixingRatios(cold=(.3, .7), hot=(.1, .9))
        sizes = Sizes([1., .3, .2], [1., 0., 0.])
        model = replace(self.model, clouds=replace(self.model.clouds, mass=sizes),
                        stripped=replace(self.model.stripped, ratios=groups))
        C = jnp.array([[[1., 0., 2.5, 0., 101., 2.5]],
                       [[1.2, 120., 6003., 0., 4., 3.]],
                       [[.8, -40., 1002., 0., 4., 2.]]])*V
        U, _ = occupied.release(g, jnp.array([1., 10., 200., 1.])*V, C)
        end, b, _, _ = stripped.transfer(g, model, self.s._replace(hot=U, cold=C), 0.)
        B, end = multifluid.compress(g, end.hot, end, self.P, model)
        assert_allclose(b.terminal, np.array([[.3], [.7]])*g.volume)
        heat = .5*np.array([.3*1.2*100.**2, .7*.8*50.**2])/1.5
        ratio = 1.+heat.sum()/150.
        z, mean = occupied.factors(ratio)
        assert_allclose(end.cold[1:, :, -1], (z*1.5*2.5+mean*heat[:, None])*g.volume)
        hot, _ = occupied.intrinsic(g, B, end.cold, True)
        assert_allclose(hot.volume/g.volume, .97*ratio**(-1./GAMMA))

    def test_shear_damps_a_cosine_and_preserves_homologous_expansion(self):
        n = 12
        g = gas.grid(np.arange(n+1.), 1.)
        mass = jnp.ones(n)
        impulse, _, _, _ = occupied._stress(g, mass, 3.*g.center, 4.)
        assert_allclose(impulse, 0., atol=1.e-13)
        g = g._replace(area=np.ones(n+1), center=np.arange(n)+.5, volume=mass, moment=0.)
        v = np.cos(np.pi*g.center/n)
        impulse, work, heat, wall = occupied._stress(g, mass, v, 4.)
        assert_allclose(v+impulse, v/(1.+16.*np.sin(.5*np.pi/n)**2), rtol=2.e-14)
        assert_allclose(impulse.sum(), wall, atol=1.e-15)
        self.assertTrue(np.all(heat > 0.))
        assert_allclose(work.sum(), -heat.sum(), rtol=2.e-14)

    def test_viscosity_bounds_short_wave_growth_in_a_drifting_pair(self):
        g, C, U = self.g, self.s.cold, self.s.hot
        c2 = occupied._waves(g, U, C)[1].sum(0)
        peak = []
        for k in [.01, 1., 100., 1000.]:
            modes = occupied.modes(g, U, C, .2, 2.*np.pi/k)
            rate = k*np.max(np.imag(modes), axis=1)
            self.assertTrue(np.all(rate <= c2/(4.*.2)))
            peak.append(rate.max())
        self.assertGreater(peak[0], 0.)
        self.assertLess(peak[-1], 0.)

    def test_diffusion_at_the_flux_memory_resonance(self):
        g, V = self.g, self.g.volume[:, None]
        # Sound speed 1, density contrast 10 and filling 0.2.
        v = .5*np.sqrt(.92)
        C = V*jnp.array([[[2., 2.*v, .3+v*v, 0., 2.]]])
        U, _ = occupied.release(g, V*jnp.array([1., 0., .9, 1.]), C)
        for k, expected in [(10., .251584), (1.e4, -.652162)]:
            modes = occupied.modes(g, U, C, .02, 2.*np.pi/k, .1)
            self.assertEqual(len(modes[0]), 5)
            assert_allclose(k*np.max(np.imag(modes), axis=1), expected, atol=1.e-6)


class DisplacedWindTests(unittest.TestCase):
    def test_entrained_eddies_keep_their_specific_energy(self):
        size = Sizes([1.e24, 3.e23], [1., 0.])
        clouds = Clouds(0., 0., size, 8.e11, f_mix=0., f_cool=1., c_drag=0.)
        model = rh.Medium(clouds=clouds, turbulence=Cascade(), internal=rh.CloudTurbulence(0.),
                          stripped=rh.StrippedGas(dispersal=0., recovery=0.),
                          displacement=rh.Displacement(1.e24))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen(), medium=model)
        seed = rh.CloudSeed([[1.e-24], [0.]], temperature=1.e4)
        s = w.initial(.1, 1.e6, 4.e7, ions=[0., 1.], eddies=(1.e7, 2.5e17), clouds=seed)
        U, ions, extra, _ = interface._stream(w.inputs, model, w.grid(s), s.U, s.ions, s.medium, 1.e9, None)
        start, end = w.profile(s), w.profile(s._replace(U=U, ions=ions, medium=extra))
        self.assertTrue(np.all(U[:, 0] < .9*s.U[:, 0]))
        for name in ("density", "total_pressure", "k", "length"):
            assert_allclose(end[name], start[name], rtol=2.e-14)
        assert_allclose(extra.cloud_K[1].sum(1), s.medium.KL[:, 0]-extra.KL[:, 0])

    def test_diffusing_eddy_energy_keeps_thermal_gas_adiabatic(self):
        R, net = 1.e18, rh.hydrogen()
        model = rh.Medium(clouds=Clouds(0., 0., 1.e24, 8.e11),
                          turbulence=Cascade(mixing=.3, decay=0.), displacement=rh.Displacement(1.e24))
        w = rh.Wind([0., R, 2.*R], R, net, medium=model)
        thermal = 3.*K_B*1.e5*net.nuclei[0]
        seed = rh.CloudSeed(8./net.nuclei[0], temperature=1.e4)
        s = w.initial([1., .5], 1.e5, ions=[0., 1.], clouds=seed,
                      eddies=(np.sqrt(thermal*np.array([2., 6.])), R))
        U, extra = multifluid._mix_eddies(model, w.grid(s), s.U, s.medium, R/np.sqrt(thermal))
        end = s._replace(U=U, medium=extra)
        a, b = w.profile(s), w.profile(end)
        self.assertGreater(b["k"][0], 1.5*a["k"][0])
        assert_allclose(b["temperature"]/a["temperature"],
                        (b["density"]/a["density"])**(GAMMA-1.), rtol=2.e-14)
        for name in ("energy", "turbulent_energy"):
            self.assertLess(abs(w.residuals(end)[name]), 2.e-14*s.initial[2])

    def test_near_unit_filling_identifies_the_shell_immediately(self):
        net = rh.hydrogen()
        model = rh.Medium(clouds=Clouds(0., 0., 1.e25, 1.e12),
                          displacement=rh.Displacement(1.e23))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, mode="cie")
        seed = rh.CloudSeed(np.array([.1, 1.-1.e-9])/net.nuclei[0], temperature=2.e5)
        s = w.initial(.1, 1.e6, ions=[0., 1.], clouds=seed)
        with self.assertRaisesRegex(rh.AdvanceError, "diffuse volume.*shell 1") as failed:
            w.advance(s, 1.e8)
        self.assertEqual(failed.exception.state.steps, 0)
        with self.assertRaisesRegex(ValueError, "available volume in shell 1"):
            w.initial(.1, 1.e6, ions=[0., 1.], clouds=replace(seed, density=2.*seed.density))

    def test_implicit_luminosity_matches_final_phase_densities(self):
        # Only the cold ionized phase cools. All its light escapes.
        rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[2., 9.],
                     impact=np.zeros((2, 2)), sigma=np.zeros((2, 1)),
                     threshold=[13.598, 0.], energy=[20.], recombination=np.zeros((2, 2)))
        net = rh.plasma(rates, 1.e-22*np.array([[[0., 0.], [1., 1.]]]*2))
        model = rh.Medium(clouds=Clouds(0., 0., 1.e25, 1.e12, c_drag=0., f_turb=0.),
                          cloud_ions=(0., 1.), implicit=True, displacement=rh.Displacement(1.e23))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, field_tol=1.e-8)
        seed = rh.CloudSeed(5./net.nuclei[0], temperature=1.e4)
        s = w.initial(1., 5.e5, ions=[1., 0.], clouds=seed)
        dt = 4.e7
        end = w.advance(s, dt)
        self.assertEqual(end.steps, 1)
        a = w.phases(end)
        luminosity = 1.e-22*net.nuclei[0]**2*(a["mass"][:, 1]*a["density"][:, 1]).sum()
        assert_allclose(end.energy[0], dt*luminosity, rtol=1.e-8)
        assert_allclose(end.photons[3] @ net.photon, dt*luminosity, rtol=1.e-8)
        p = w.profile(end)["pressure"]/w.profile(s)["pressure"]
        assert_allclose((a["density"][:, 0]*net.nuclei[0])**GAMMA, p)
        self.assertTrue(np.all(p < .997))

    def test_illuminated_moving_wind_budgets_and_restart(self):
        R = 3.e18
        sizes = Sizes([1.e29, 3.e29, 3.e28, 9.e28, 2.e28, 6.e28], [.5, .5, 0., 0., 0., 0.])
        clouds = Clouds(2.e18, 1.e6, sizes, 8.e11)
        groups = rh.MixingRatios(cold=(.5, .5), hot=(.1, .9))
        model = rh.Medium(clouds=clouds, layers=2, implicit=True, cloud_floor=300.,
                          internal=rh.CloudTurbulence(1.e5), displacement=rh.Displacement(1.e24),
                          turbulence=Cascade(.15, R/5, mixing=.2, separate_wakes=True),
                          wake=Wake(fraction=.2, entrainment=0.),
                          stripped=rh.StrippedGas(stirring=.2, support=.25, capture=.85,
                                                  breakup=2., ratios=groups))
        wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), photons=1.e43,
                       mass=1.e19, power=2.e34, material_face=4, medium=model)
        seed = rh.CloudSeed(np.array(sizes.weights)[:, None]*1.e-24, 1.e6, 1.e4)
        start = wind.initial(.1, 1.e6, 4.e7, ions=[0., 1.], clouds=seed, eddies=(1.e6, R/5))
        s = wind.advance(start, 1.e9)
        a = wind.phases(s)
        assert_allclose((a["mass"]/a["density"]).sum(1), wind.grid(s).volume, rtol=2.e-14)
        self.assertGreater(wind.transfers(s)["viscous_heat"].sum(), 0.)
        hot = wind.transfers(s)["parcel_entrained"]
        self.assertTrue(np.all(hot > 0.))
        assert_allclose(hot[2:], 9.*hot[:2])
        self.assertEqual(len(wind.pressure_modes(s, R)), 6)
        self.assertGreater(wind.transfers(s)["wake"], 0.)
        self.assertTrue(np.all(wind.profile(s)["k_wake"] > 0.))
        b = wind.residuals(s)
        for i, key in enumerate(("mass", "momentum", "energy")):
            assert_allclose(b[key]/start.initial[i], 0., atol=2.e-12)
        assert_allclose(b["internal_energy"]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(b["turbulent_energy"]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(b["photons"]/s.photons.sum(), 0., atol=2.e-12)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wind.npz"
            wind.save(s, path)
            for x, y in zip(jax.tree.leaves(wind.advance(s, 2.e9)),
                            jax.tree.leaves(wind.advance(wind.resume(path), 2.e9))):
                assert_array_equal(x, y)

    def test_moving_face_in_a_channel_of_variable_filling(self):
        R, n = 1.e18, 16
        tube = Tabulated(R, [R, n*R], [R**2, R**2])
        clouds = Clouds(0., 0., 1.e29, 8.e11, f_turb=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e24))
        net = rh.hydrogen()
        wind = rh.Wind(np.arange(n+1)*R, R, net, mode="cie", geometry=tube, medium=model,
                       material_face=8, cie_curve=([10., 1.e8], [0., 0.]))
        fraction = .1 + .03*np.arange(n) + .2*(np.arange(n) > 7)
        rho = .1/net.nuclei[0]
        seed = rh.CloudSeed(10.*rho*fraction, 3.e6, 2.e5)
        start = wind.initial(.1, 1.e6, 3.e6, ions=[0., 1.], clouds=seed)
        s = wind.advance(start, 2.e9)
        q = wind.profile(s)
        # The closed base of the tube disturbs the innermost cells.
        assert_allclose(q["density"][8:13], rho, rtol=2.e-12)
        assert_allclose(q["velocity"][8:13], 3.e6, rtol=2.e-12)
        assert_allclose(q["pressure"][8:13], wind.profile(start)["pressure"][0], rtol=2.e-12)
        self.assertGreater(s.contact_radius, start.contact_radius)

    def test_homologous_sphere_has_the_common_adiabatic_pressure(self):
        R = 3.e18
        clouds = Clouds(0., 0., 1.e29, 8.e11, f_turb=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, displacement=rh.Displacement(6.e22))
        net = rh.hydrogen()
        w = rh.Wind(np.linspace(0., R, 33), R, net, mode="cie", medium=model,
                    cie_curve=([10., 1.e8], [0., 0.]))
        x = w.inputs.grid.center/R
        rho = .1/net.nuclei[0]
        # Cold gas occupies 20% of each cell and is 10 times denser.
        seed = rh.CloudSeed(2.*rho, 1.e7*x, 8.e4)
        start = w.initial(.1, 4.e5, 1.e7*x, ions=[0., 1.], clouds=seed)
        end = w.advance(start, .18*R/1.e7)
        ratio = w.profile(end)["pressure"]/w.profile(start)["pressure"]
        assert_allclose(ratio[(x>.35) & (x<.7)], 1.18**(-3.*GAMMA), rtol=.006)
