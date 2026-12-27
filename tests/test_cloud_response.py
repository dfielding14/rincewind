"""Thermodynamics and light through clouds with a finite response time."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Exchange
from rincewind.feedback import Wake
from rincewind.physics import GAMMA
from rincewind.radhydro import buoyancy, interface, irradiance, matter, reactions, response
from rincewind.radiation.atoms import K_B


def parcel(**kw):
    """Hydrogen and a static hot bath. Disable all atomic processes."""
    rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[1., 9.],
                 impact=np.zeros((2, 2)), sigma=[[0.], [0.]],
                 threshold=[13.6, 0.], energy=[20.], recombination=np.zeros((2, 2)))
    net = rh.plasma(rates, np.zeros((2, 2, 2)))
    model = rh.Medium(clouds=Clouds(0., 0., 1.e28, 1.e12), implicit=True,
                      response=1./3., **kw)
    wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, self_light=False)
    start = wind.initial(.1, 1.e6, ions=[0., 1.],
                         clouds=rh.CloudSeed(1.e-25, temperature=300.))
    return wind, start


@jax.jit
def density_target(f, w, k, u):
    return response.target(response.Relaxation(f, w, k), u)


class ResponseTests(unittest.TestCase):
    def test_denser_cloud_shields_the_same_mean_ion_column(self):
        wind, s = parcel()
        seed = rh.CloudSeed(1.e-25, temperature=300., pressure_ratio=8.)
        dense = wind.initial(.1, 1.e6, ions=[0.,1.], clouds=seed)
        assert_array_equal(rh.columns(wind, dense, 0.), rh.columns(wind, s, 0.))
        p, model = wind.inputs, wind.options.medium
        def exposure(state):
            a = matter.phases(p.grid, state.U, state.ions, state.medium, model.layers)
            _, v, d, paths, _ = irradiance.optics(p, model, a, state.medium)
            # Use one very thin and one very thick synthetic band.
            area = a.mass[:,1:,None]*jnp.array([1.e-9, 1.e12])
            return irradiance.exposure(model.layers, v, d, paths, area, 0.*area)[0]
        fraction = exposure(dense)/exposure(s)
        assert_allclose(fraction[...,0], 1., atol=1.e-10)
        assert_allclose(fraction[...,1], .25, atol=1.e-10)
        checks = rh.cloud_checks(wind, dense)
        assert_allclose(checks["pressure_ratio"], 8.)
        assert_allclose(checks["response_motion"], 3.*(1.-8.**(-.2)))

    def test_initial_surface_speed_matches_wave_curve(self):
        # Density and exterior pressure set to one. Test both sides of balance.
        ratio = np.geomspace(1.e-10, 1.e10, 81)
        c = np.sqrt(GAMMA*ratio)
        speed = (ratio-1.)/(np.sqrt(GAMMA)*response.impedance(ratio))
        shock = (ratio-1.)*np.sqrt(.75/(1.+.25*ratio))
        rare = 3.*c*(1.-ratio**(-.2))
        assert_allclose(speed, np.where(ratio <= 1., shock, rare), rtol=2.e-14)

    def test_turbulent_adiabat_and_capacity(self):
        f = jnp.array([0., .01, .3, 1.])[:, None]
        w, k = 1., .3
        u = jnp.geomspace(1.e-3, 1.e3, 61)[None]
        target, capacity, scale = density_target(f, w, k, u)
        energy = u+k*scale**(1.-GAMMA)
        assert_allclose(scale, (1.-f)+(GAMMA-1.)*f*energy/w, rtol=2.e-13)
        assert_allclose(target, energy+w*(scale-1.+f))
        delta = 1.e-5
        numeric = (density_target(f, w, k, u*np.exp(delta))[0]
                   -density_target(f, w, k, u*np.exp(-delta))[0])/(2.*delta)
        assert_allclose(capacity, numeric, rtol=4.e-8)

    def test_hot_pressure_jump_leaves_cloud_temperature_unchanged(self):
        wind, s = parcel()
        g, e = wind.inputs.grid, s.medium
        V = e.cloud_V.sum((0,2))
        start = buoyancy.pressure(g, s.U)
        shock = s.U.at[:,2].multiply(80.)
        U, C = response.work(g, shock, e.cold, e.cloud_V, (1.,))
        factor = 1.+(GAMMA-1.)*V/g.volume
        assert_allclose((buoyancy.pressure(g, U)-start)/start, 79./factor)
        end = s._replace(U=U, medium=e._replace(cold=C))
        assert_array_equal(wind.phases(end)["temperature"][:,1:], wind.phases(s)["temperature"][:,1:])
        assert_allclose(U[:,2]+C[0,:,2], shock[:,2]+e.cold[0,:,2])
        assert_array_equal(rh.columns(wind, end, 0.), rh.columns(wind, s, 0.))
        assert_allclose(rh.cloud_checks(wind,end)["sound_time"], rh.cloud_checks(wind,s)["sound_time"])

    def test_stream_crossing_a_pressure_jump(self):
        bath, _ = parcel()
        clouds = replace(bath.options.medium.clouds, f_mix=0., f_cool=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, response=1.e12)
        edges = 1.e18*np.array([0., 1., 1.3, 2., 3., 4.])
        wind = rh.Wind(edges, 1.e18, bath.inputs.plasma, medium=model)
        step = np.array([1., 1., 100., 100., 100.])
        seed = rh.CloudSeed(1.e-26, velocity=2.e6, temperature=300., pressure_ratio=1./step)
        s = wind.initial(.1, 1.e5*step, ions=[0.,1.], clouds=seed)
        g, e = wind.inputs.grid, s.medium
        P = buoyancy.pressure(g, s.U)
        force = response._force(g, s.U, e.cloud_V)
        assert_allclose(np.sum(force/e.cloud_V.sum(-1)*np.diff(edges)), P[0]-P[-1])
        q = wind.phases(s)
        # Let material cross into empty cells, both up and down a
        # pressure step. Its initial optical depth should travel with it.
        seed = replace(seed, density=np.where(step==1., 1.e-26, 0.))
        for P in (step, 100./step):
            s = wind.initial(.1, 1.e5*P, ions=[0., 1.], clouds=replace(seed, pressure_ratio=1./P))
            end = wind.advance(s, 5.e9)
            final = wind.phases(end)
            self.assertGreater(final["mass"][2,1], 0.)
            used = final["mass"][:,1]>0.
            assert_allclose(final["density"][used,1], q["density"][used,1], rtol=1.e-9)
            assert_allclose(final["cloud_radius"][0,used], q["cloud_radius"][0,used], rtol=1.e-9)
            r = wind.residuals(end)
            assert_allclose(r["momentum"]/np.sqrt(s.initial[0]*s.initial[2]), 0., atol=1.e-12)
            assert_allclose(r["energy"]/s.initial[2], 0., atol=1.e-12)

    def test_implicit_pulse_between_constant_volume_and_pressure(self):
        wind, s = parcel()
        p, g = wind.inputs, wind.inputs.grid
        a = matter.phases(g, s.U, s.ions, s.medium, (1.,))
        heat = jnp.zeros_like(a.heat).at[:,1].set(-.8*a.heat[:,1]/GAMMA)
        tau = rh.cloud_checks(wind, s)["sound_time"][0,0]/3.
        apply = jax.jit(reactions.apply, static_argnames="opt")
        for dt in (tau*1.e-6, tau, tau*1.e6):
            U, y, e, _, _, _, cost, error, _, ok = apply(
                p, wind.options, g, p.chords, s.U, s.ions, s.medium, dt,
                p.history[1][0,2:], s.flux, None, heating=heat)
            self.assertTrue(ok)
            self.assertLessEqual(error, wind.options.field_tol)
            self.assertEqual(cost, 0.)
            q = wind.phases(s._replace(U=U, ions=y, medium=e))
            frac = dt/(dt+tau)
            assert_allclose(q["temperature"][:,1]/300., .2+.8*response.BETA*frac)
            assert_allclose(e.cloud_V/s.medium.cloud_V, 1.-.8/GAMMA*frac)
            assert_allclose(e.cold[0,:,2]-s.medium.cold[0,:,2], heat[:,1], rtol=1.e-12)

    def test_changing_hot_pressure_and_floor_fund_cloud_work(self):
        wind, s = parcel()
        p, g = wind.inputs, wind.inputs.grid
        opt = replace(wind.options, temperature_floor=2.e5)
        a = matter.phases(g, s.U, s.ions, s.medium, (1.,))
        V = s.medium.cloud_V[0, :, 0]
        apply = jax.jit(reactions.apply, static_argnames="opt")
        for scale in (3., -.9):
            heat = jnp.zeros_like(a.heat).at[:,0].set(scale*a.heat[:,0])
            U, y, e, _, _, _, cost, error, _, ok = apply(
                p, opt, g, p.chords, s.U, s.ions, s.medium, 1.e24,
                p.history[1][0,2:], s.flux, None, heating=heat)
            self.assertTrue(ok)
            self.assertLessEqual(error, opt.field_tol)
            end = s._replace(U=U, ions=y, medium=e)
            q = wind.phases(end)
            assert_allclose(q["cloud_pressure_ratio"], 1., rtol=1.e-9)
            change = V*(buoyancy.pressure(g, U)-buoyancy.pressure(g, s.U))
            assert_allclose(e.cold[0,:,2]-s.medium.cold[0,:,2], change, rtol=1.e-12)
            assert_allclose((U[:,2]-s.U[:,2]+change).sum(), heat.sum()+cost)
            if scale < 0.:
                assert_allclose(q["temperature"][:,0], opt.temperature_floor)
                self.assertGreater(cost, 0.)

    def test_stripping_carries_displacement_and_physical_heat(self):
        wind, s = parcel()
        p, g = wind.inputs, wind.inputs.grid
        e = s.medium
        def law(local, model, rates):
            return Exchange(loss=.1*local.M)
        model = replace(wind.options.medium, clouds=replace(wind.options.medium.clouds, law=law))
        opt = replace(wind.options, medium=model)
        exchange = jax.jit(interface.exchange, static_argnames="opt")
        for factor in [.01, 10.]:
            hot = s.U.at[:,2].multiply(factor)
            hot, C = response.work(g, hot, e.cold, e.cloud_V, (1.,))
            U, _, new, lost, _, _ = exchange(p, opt, g, hot, s.ions, e._replace(cold=C), 0., 1.)
            self.assertEqual(lost, 0.)
            remain = 1.-.1*(1.-.05)
            assert_allclose(new.cloud_V/e.cloud_V, remain)
            assert_allclose(new.cold[0,:,2]/C[0,:,2], remain)
            assert_allclose(U[:,2]-hot[:,2], C[0,:,2]*(1.-remain), rtol=1.e-9)

    def test_growth_adds_volume_at_ambient_pressure(self):
        wind, s = parcel()
        p, g = wind.inputs, wind.inputs.grid
        e = s.medium
        def law(local, model, rates):
            return Exchange(grow=.01*local.M)
        model = replace(wind.options.medium, clouds=replace(wind.options.medium.clouds, law=law))
        opt = replace(wind.options, medium=model)
        exchange = jax.jit(interface.exchange, static_argnames="opt")
        for factor in [.02, 5.]:
            hot, C = response.work(g, s.U.at[:,2].multiply(factor), e.cold, e.cloud_V, (1.,))
            U, _, new, lost, _, _ = exchange(p, opt, g, hot, s.ions, e._replace(cold=C), 0., 1.)
            gain = (new.cold[..., 0]-C[..., 0])/C[..., 0]
            self.assertGreater(gain.min(), 0.)
            ratio = buoyancy.pressure(g, s.U)/buoyancy.pressure(g, hot)
            assert_allclose(new.cloud_V[...,0]/e.cloud_V[...,0], 1.+gain*ratio)
            assert_allclose(new.cold[...,2]-C[...,2], e.cold[...,2]*gain)
            assert_allclose((hot[:,2]-U[:,2]).sum(), (new.cold[...,2]-C[...,2]).sum()+lost)

    def test_irradiated_skin_and_restart(self):
        R = 3.e18
        net = rh.hydrogen()
        model = rh.Medium(clouds=Clouds(1e18, 2e6, 1.e30, K_B*1.e3*net.nuclei[0]),
                          layers=2, exchange_depth=.15, skin_heat=.01, cloud_floor=100.,
                          source_fraction=.25,
                          turbulence=Cascade(.1, R/4., mixing=.2, flux_memory=True), wake=Wake(),
                          implicit=True, response=1./3., internal=rh.CloudTurbulence(3.e5))
        wind = rh.Wind(np.linspace(0., 2*R, 5), R, net, medium=model,
                       mass=1.e19, power=1.e34, photons=1.e41)
        s = wind.initial(.1, 1.e6, 2.e7, ions=[0., 1.],
                         clouds=rh.CloudSeed(1.e-25, velocity=.5e7, temperature=500.))
        end = wind.advance(s, 1.e10)
        q = wind.phases(end)
        self.assertGreater(abs(q["cloud_pressure_ratio"]-1.).max(), .1)
        self.assertGreater((q["flux"][:,-1,0]-q["flux"][:,1,0]).max(), 0.)
        ledger = wind.transfers(end)
        for field in ("growth", "shedding", "internal_drive", "internal_shed"):
            self.assertGreater(ledger[field], 0.)
        residual = wind.residuals(end)
        assert_allclose(residual["mass"]/end.initial[0], 0., atol=1.e-12)
        assert_allclose(residual["turbulent_energy"]/end.initial[2], 0., atol=1.e-12)
        assert_allclose(residual["energy"]/end.initial[2], 0., atol=1.e-12)
        assert_allclose(residual["internal_energy"]/ledger["internal_seed"], 0., atol=1.e-12)
        assert_allclose(residual["photons"]/(1.+end.photons.sum(0)), 0., atol=1.e-12)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.npz"
            wind.save(end, path)
            assert_array_equal(wind.resume(path).medium.cloud_V, end.medium.cloud_V)
