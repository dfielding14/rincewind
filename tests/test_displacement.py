"""Complementary phase volumes and an effective velocity stress."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import cloud_skin, cloud_sources, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail, MixingParcel
from rincewind.clouds import Clouds, Exchange, Sizes, sphere_measure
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
                         dict(displacement=self.model.displacement, response=1./3.,
                              stripped=self.model.stripped)):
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

    def test_surface_transfer_uses_compressed_layers_and_full_cell_geometry(self):
        # P=100, V_hot=1, V_cloud=.25. The skin is twice as hot as the core.
        weights = (.75, .25)
        hot = jnp.array([[1., 0., 150., 1., 0., 0.]])
        C = jnp.array([[[1., 0., 62.5, 0., 1., 37.5, 25.]]])

        def probe(s, book):
            return jnp.stack([s.pressure[0], s.volume[0], s.rho[0], s.temperature[0, 0]])

        def transfer(grow, loss):
            model = Clouds(0., 0., 1., 25., law=lambda *args: Exchange(grow, loss))
            return cloud_sources.exchange_cells(
                hot, C, jnp.ones(1), jnp.zeros(1), 1., model, temperature=jnp.array([[25.]]),
                cell_volume=jnp.array([1.25]), skin=weights, emit=probe)[2]

        # Peeling exposes cooler gas. It changes the open volume at constant P.
        b = transfer(0., .02)
        shed, final = cloud_skin.thermal(weights, C, jnp.zeros((1, 1)), jnp.full((1, 1), .01))
        assert_allclose(b.photons, [100., 1.25, 1.01/(1.+.01*shed.item()/250.), .4*final.item()])
        assert_allclose(b.radiation, 0.)

        # Condensation keeps h_skin/h_hot fixed. Check cubic local error
        # against the integrated pressure equation in docs/displacement.md.
        errors = []
        for grow in (.02, .01):
            b = transfer(grow, 0.)
            assert_allclose(b.photons[3], 40.*(b.photons[0]/100.)**.4)
            exact = -187.5*np.expm1(GAMMA*np.log1p(-.48*grow))
            errors.append(abs(b.radiation.item()-exact))
        self.assertLess(errors[1], .14*errors[0])

    def test_cloud_tail_uses_intrinsic_pressure_on_its_surviving_head(self):
        # Each phase occupies half the cell. Hot rho=1, P_thermal=80,
        # P_total=100. One cloud has volume 1 and a half-radius head.
        hot = jnp.array([[1., 4., 158., 1.]])
        C = jnp.array([[[4., -8., 258., 0., 1.]]])
        model = Clouds(0., 0., 4., 25., c_drag=.5, law=CloudTail())
        dt = 1.e-9
        _, _, b, _ = cloud_sources.exchange_cells(
            hot, C, jnp.ones(1), jnp.zeros(1), dt, model, cell_volume=jnp.array([2.]),
            temperature=jnp.array([[25.]]), surface=4.*sphere_measure(C),
            retained_mass=C[..., 0]/8., KL=jnp.array([[30., 30.]]), confinement=True,
            fields=lambda s: dict(inv_capture=3.))
        r = (3./(4.*np.pi))**(1./3.)
        mach2 = 6.**2/(GAMMA*80.)
        pressure = 80.*((1.+mach2/3.)**2.5-1.)  # subsonic stagnation excess
        assert_allclose(b.drag/dt, .5*np.pi*(r/2.)**2*pressure, rtol=1.e-7)
        v = 6.*model.f_turb
        da = 3.*r/(2.*v)
        speed = v*min(da**.5, da**.25)
        area = 4.*np.pi*r*r*.5*(.5+3.)
        assert_allclose(b.grow/dt, model.f_cool*area*speed, rtol=1.e-7)

    def test_pressure_collapse_converges_in_a_closed_cell(self):
        # Begin at P=1 and f=.001. Prescribe capture of 99.9% of the
        # diffuse mass with no slip, transport or other cooling.
        g, V = self.g, self.g.volume
        C = V[:, None]*jnp.array([[[1., 0., .0025, 0., 1., .0025]]])
        U, _ = occupied.release(g, V[:, None]*jnp.array([1., 0., 1.5, 1.]), C)
        clouds = Clouds(0., 0., 1., .001, law=lambda s, *_: Exchange(s.volume[None]))

        @jax.jit
        def advance(n):
            def capture(_, state):
                s, lost = state
                hot, E = occupied.intrinsic(g, s.hot, s.cold, True)
                P = buoyancy.pressure(hot, E)
                dt = (1.-.001**(1./n))*E[0, 0]/V[0]
                theta = cloud_sources.cloud_temperature(s.cold, g.phi, clouds)
                _, cold, b, _ = cloud_sources.exchange_cells(
                    jnp.column_stack((E, jnp.zeros_like(V))), s.cold, hot.volume,
                    g.phi, dt, clouds, temperature=theta, cell_volume=V)
                B = s.hot+b.hot[:, :4]
                B, end = multifluid.compress(g, B, s._replace(cold=cold), P, self.model)
                return end._replace(hot=B), lost+b.radiation.sum()

            start = self.s._replace(hot=U, cold=C)
            return jax.lax.fori_loop(0, n, capture, (start, 0.))

        errors = []
        for n in (256, 512):
            s, lost = advance(n)
            hot, E = occupied.intrinsic(g, s.hot, s.cold, True)
            P = buoyancy.pressure(hot, E)
            errors.append(abs(P/(1.-.999**3)**GAMMA-1.).max())
            assert_allclose(1.-hot.volume/V, 2./3., atol=.0002)
            assert_allclose(s.hot[:, 2].sum()+s.cold[..., 2].sum()+lost, 1.5*V.sum(), rtol=2.e-13)
        self.assertLess(errors[0], .0004)
        self.assertLess(errors[1], .26*errors[0])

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
    def test_escaping_parcels_and_eddy_enthalpy_still_radiate_with_skin_heat(self):
        self.check_parcel_heating()

    def test_partial_losses_and_illumination_with_delayed_volume_work(self):
        self.check_parcel_heating(response=1./3.)

    def check_parcel_heating(self, response=None):
        R, dt = 1.e18, 1.e5
        net = rh.hydrogen([13.6, 55., 500.])
        net.bands[:] = net.power[..., None]*np.array([.3, .1])/net.photon
        sizes = Sizes((1.e28, 1.e30), (.5, .5))
        law = MixingParcel(partial_cooling=True, stretch=.2)
        clouds = Clouds(0., 0., sizes, 8.e11, law=law)
        model = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e24), response=response,
                          layers=2, exchange_depth=.25, skin_heat=1., implicit=True,
                          interface_light="path", slip_heat=1., turbulence=Cascade(),
                          wake=Wake(), internal=rh.CloudTurbulence(1.e5, capture=.8))
        w = rh.Wind([0., R, 2.*R], R, net, medium=model)
        ratios = None if response is None else [[1.6], [.7]]
        seed = rh.CloudSeed(5.e-23, velocity=[[-2.e6], [2.e6]], temperature=1.e4,
                            pressure_ratio=ratios)
        s = w.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=seed, eddies=(4.e6, R/5.))
        step = jax.jit(interface.exchange, static_argnames="opt")
        U, ions, extra, loss, change, heat = step(
            w.inputs, w.options, w.grid(s), s.U, s.ions, s.medium, 0., dt)
        end = s._replace(U=U, ions=ions, medium=extra)
        self.assertLess(change, 1.)
        b = w.transfers(end)
        for key in ("growth", "shedding", "internal_capture", "skin_heat", "partial_loss", "dropout"):
            self.assertGreater(b[key], 0.)
        # Midpoint compression changes the specific eddy energy slightly.
        assert_allclose(loss-b["partial_loss"], GAMMA*b["dropout"], rtol=.002)
        assert_allclose(dt*extra.interface.sum(0)*net.photon/loss, [.3, .1], rtol=1.e-12)
        a, z = w.phases(s), w.phases(end)
        V = w.grid(s).volume
        assert_allclose((z["mass"]/z["density"]).sum(1), V)

        def mean_pressure(state, phases):
            P = w.profile(state)["total_pressure"]
            if response is None:
                return P
            f = (phases["mass"]/phases["density"])[:, 1:]/V[:, None]
            return P+((phases["cloud_pressure"]-P[:, None])*f).sum(1)

        pressure = mean_pressure(end, z)-mean_pressure(s, a)
        kinetic = .5*(z["mass"]*z["velocity"]**2-a["mass"]*a["velocity"]**2).sum()
        assert_allclose((pressure*V).sum()/(GAMMA-1.)+kinetic, -loss-heat.sum(), rtol=1.e-7)
        for key in ("internal_energy", "turbulent_energy"):
            assert_allclose(w.residuals(end)[key]/s.initial[2], 0., atol=2.e-14)

    def test_moving_cloud_tail_preserves_head_and_area_through_viscous_work(self):
        R = 3.e18
        clouds = Clouds(0., 0., 1.e28, 8.e11, law=CloudTail(cooling_fraction=.98))
        model = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e25),
                          layers=2, exchange_depth=.2, skin_heat=.1, implicit=True,
                          slip_heat=1., interface_light="path")
        w = rh.Wind(np.linspace(0., 2.*R, 7), R, rh.hydrogen(), medium=model,
                    material_face=4, photons=1.e43)
        s = w.initial(1., 1.e6, 3.e7, ions=[0., 1.],
                      clouds=rh.CloudSeed(3.e-23, 1.e6, 1.e4))
        # An already grown tail with half the sphere radius in its head.
        m = s.medium._replace(retained_mass=s.medium.retained_mass/8., surface=4.*s.medium.surface)
        s = s._replace(medium=m)
        _, viscous, _, _ = multifluid.viscous(w.grid(s), s.U, m, 1.e7, model)
        assert_array_equal(viscous.retained_mass, m.retained_mass)
        assert_array_equal(viscous.surface, m.surface)
        a = w.phases(s)
        sphere = 4.*np.pi*a["cloud_radius"]**2*m.cold[..., 4]
        assert_allclose(a["interface_area"]/sphere, .5*(.5+3.))
        end = w.advance(s, 1.e7)
        a = w.phases(end)
        self.assertGreater(end.contact_radius, s.contact_radius)
        assert_allclose((a["mass"]/a["density"]).sum(1), w.grid(end).volume, rtol=1.e-13)
        self.assertLess(a["cloud_retained_mass"].sum(), m.retained_mass.sum())
        self.assertTrue(np.all(a["cloud_retained_mass"] <= end.medium.cold[..., 0]))
        t = w.transfers(end)
        for key in ("growth", "shedding", "mixing_loss", "skin_heat", "viscous_heat"):
            self.assertTrue(np.all(t[key] > 0.))
        residual = w.residuals(end)
        for i, key in enumerate(("mass", "momentum", "energy")):
            assert_allclose(residual[key]/s.initial[i], 0., atol=2.e-12)
        assert_allclose(residual["photons"]/end.photons.sum(), 0., atol=2.e-12)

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
