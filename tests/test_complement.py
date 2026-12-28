"""Independent stream pressures in a finite volume of wind."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.feedback import Wake
from rincewind.geometry import Tabulated
from rincewind.physics import GAMMA
from rincewind.radhydro import compression, matter, occupied, response
from rincewind.radiation.atoms import K_B


def hydrogen(cooling=0.):
    rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[2., 9.],
                 impact=np.zeros((2, 2)), sigma=np.zeros((2, 1)),
                 threshold=[13.598, 0.], energy=[20.], recombination=np.zeros((2, 2)))
    return rh.plasma(rates, cooling*np.array([[[0., 0.], [1., 1.]]]*2))


class Complement(unittest.TestCase):
    def test_steep_pressure_drop_at_the_open_boundary(self):
        R = 1.e18
        tube = Tabulated(R, [R, 3.*R], [R**2, R**2])
        w = rh.Wind(R*np.arange(4), R, rh.hydrogen(), geometry=tube,
                    mode="cie", cie_curve=([10., 1.e8], [0., 0.]))
        g = w.inputs.grid
        P = jnp.array([1., 10., 1.])
        V = .2*g.volume[None, :, None]
        face = occupied.face_pressure(g, P)
        assert_allclose(face[-2:], [5.5, 0.])
        cloud = jnp.ones((1, 3, 4)).at[..., 2].set(V[..., 0]).at[..., 3].set(0.)
        gas = jnp.ones((3, 3))
        _, kicked = response.kick(g, gas, cloud, V, 1., pressure=P)
        assert_allclose(kicked[0, -1, 1], 1.+5.5*V[0, -1, 0]/R)
        H = occupied.Offset(P, .8*jnp.ones(3), P, cloud)
        F = occupied.flux(g, H, gas, gas, jnp.zeros((4, 3)))
        assert_allclose(F[-1, 2], 0.)

    def test_shortest_pressure_wave_at_high_filling(self):
        # In a supersonic wind this alternating pressure should decay
        # by the usual Euler RK2 factor. Upwinding the exterior work
        # separately gives an amplitude of 1.985 at rest.
        net = rh.hydrogen()
        R, n, T, f = 1.e18, 72, 1.e6, .9
        sound = np.sqrt(GAMMA*2.*net.nuclei[0]*K_B*T)
        density = .1/net.nuclei[0]
        pressure = density*sound**2/GAMMA
        tube = Tabulated(R, [R, n*R], [R**2, R**2])
        clouds = Clouds(0., 0., 1.e28, 8.e11, f_mix=0., f_cool=0., c_drag=0.)
        medium = rh.Medium(clouds=clouds, displacement=rh.Displacement(.1*R*sound),
                           response=1.e12)
        w = rh.Wind(np.arange(n+1)*R, R, net, mode="cie", geometry=tube, medium=medium,
                    cie_curve=([10., 1.e8], [0., 0.]))
        perturb = 1.e-5*(-1.)**np.arange(n)
        speed = 2.*sound/np.sqrt(1.-f)
        u = speed*np.minimum(1., np.minimum(np.arange(n), np.arange(n)[::-1])/16.)
        step = .11
        expected = 1.-2.*step*(1.-step)+step**2/2.
        for drift in (0., -.8, 1.):
            seed = rh.CloudSeed(10.*f*density, drift*u, .2*T, pressure_ratio=1./(1.+perturb))
            start = w.initial(.1, T*(1.+perturb), u, ions=[0., 1.], clouds=seed)
            end = w.advance(start, step*R/speed)
            self.assertEqual(end.steps, 1)
            gain = (w.profile(end)["pressure"]/pressure-1.)/perturb
            assert_allclose(np.mean(gain[n//3:2*n//3]), expected, rtol=1.e-6)

    def test_fast_response_approaches_common_pressure(self):
        # When only the wind is heated, implicit layer work differs
        # quadratically from reversible work in the unheated cloud.
        V = jnp.array([[.6, .4]])
        M = jnp.ones_like(V)
        E = V/(GAMMA-1.)
        rate = response.Relaxation(jnp.ones(2), V.ravel(), None)
        for excess in (.1, .01, .001):
            Q = E.at[0, 0].add(excess/(GAMMA-1.))
            p, energy, scale, _ = compression.step(rate, M, Q, None, False)
            assert_allclose(p, 1.+excess)
            assert_allclose((GAMMA-1.)*energy/(V*scale), 1.+excess)
            error = energy[0, 1]/E[0, 1] - (1.+excess)**response.BETA
            self.assertGreater(error, .10*excess**2)
            self.assertLess(error, .12*excess**2)

    def test_reversible_eddies_and_floor_at_the_new_density(self):
        V = jnp.array([[.2, .3, .5]])
        E = V*jnp.array([1., 3., .2])/(GAMMA-1.)
        minimum = jnp.array([[0., 2., 0.]])
        K = .4*E
        M = jnp.ones_like(V)
        rate = response.Relaxation(jnp.array([1., .2, .8]), V.ravel(), K.ravel())
        p, energy, ratio, cost = compression.step(rate, M, E, minimum, True)
        thermal = energy-K*ratio**(1.-GAMMA)
        self.assertGreater(cost[0, 1], 0.)
        assert_allclose(thermal[0, 1], minimum[0, 1], rtol=2.e-14)
        assert_allclose((V*ratio).sum(), 1., rtol=2.e-14)
        assert_allclose(energy.sum(), (E+cost).sum(), rtol=2.e-14)
        assert_allclose((GAMMA-1.)*energy[:, :1]/(V*ratio)[:, :1], p)
        self.assertTrue(np.all(thermal*ratio**(GAMMA-1.) >= E-K))
        a = matter.Phases(M, None, None, None, None, None)
        needed, _, actual = compression.trial(rate, a, thermal.ravel())
        assert_allclose(needed, (E+cost).ravel(), rtol=2.e-14)
        assert_allclose(actual, ratio.ravel(), rtol=2.e-14)

    def test_crossing_sixty_percent_filling(self):
        net = hydrogen()
        model = rh.Medium(clouds=Clouds(0., 0., 1.e24, 1.e12, c_drag=0., f_turb=0.),
                          cloud_ions=(0., 1.), implicit=True, response=1./3.,
                          displacement=rh.Displacement(1.e23))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        seed = rh.CloudSeed(3./net.nuclei[0], temperature=4.e4, pressure_ratio=2.)
        s = w.initial(.1, 1.e6, ions=[0., 1.], clouds=seed)
        before = w.phases(s)
        with self.assertRaisesRegex(ValueError, "volume in shell"):
            w.initial(.1, 1.e6, ions=[0., 1.],
                      clouds=rh.CloudSeed(6./net.nuclei[0], temperature=4.e4, pressure_ratio=2.))
        assert_allclose(before["filling"], .6)
        assert_allclose(before["cloud_pressure_ratio"], 2.)
        assert_allclose(s.U[:, 2]/s.initial[2], 0., atol=2.e-14)
        local, _ = rh.cloud_rates(w, s)
        assert_allclose(local.rho, before["density"][:, 0])
        assert_allclose(local.pressure, w.profile(s)["pressure"])
        tau = rh.cloud_checks(w, s)["response_time"][0, 0]
        out = w.advance(s, .01*tau)
        self.assertEqual(out.steps, 1)
        after = w.phases(out)
        self.assertTrue(np.all(after["filling"] > .6))
        active = .01/1.01
        pressure = (.4+active*1.2)/(.4+active*.6)
        assert_allclose(w.profile(out)["pressure"]/w.profile(s)["pressure"], pressure, rtol=1.e-12)
        assert_allclose((after["mass"]/after["density"]).sum(1), w.grid(out).volume)
        assert_allclose(w.residuals(out)["energy"]/s.initial[2], 0., atol=2.e-13)
        volume = (.4*w.grid(out).volume)
        ratio = before["density"][:, 0]/after["density"][:, 0]
        energy = volume*w.profile(s)["pressure"]/(GAMMA-1.)
        excess = (energy*(pressure*ratio-ratio**(1.-GAMMA))).sum()
        assert_allclose(w.transfers(out)["compression_bias"], excess, rtol=1.e-10)
        self.assertEqual(len(w.pressure_modes(out, 1.e18)[0]), 5)

    def test_implicit_luminosity_at_both_final_densities(self):
        net = hydrogen(1.e-22)
        model = rh.Medium(clouds=Clouds(0., 0., 1.e24, 1.e12, c_drag=0., f_turb=0.),
                          cloud_ions=(0., 1.), implicit=True, response=.1,
                          displacement=rh.Displacement(1.e23))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, field_tol=1.e-8)
        seed = rh.CloudSeed(3./net.nuclei[0], temperature=4.e4, pressure_ratio=1.7)
        s = w.initial(.1, 1.e6, ions=[0., 1.], clouds=seed)
        dt = 1.e7
        end = w.advance(s, dt)
        self.assertEqual(end.steps, 1)
        a = w.phases(end)
        L = 1.e-22*net.nuclei[0]**2*(a["mass"]*a["density"]).sum()
        assert_allclose(end.energy[0], dt*L, rtol=1.e-8)
        assert_allclose(end.photons[3] @ net.photon, dt*L, rtol=1.e-8)
        self.assertGreater(a["cloud_pressure_ratio"].min(), 1.1)

    def test_moving_contact(self):
        R, n = 1.e18, 16
        tube = Tabulated(R, [R, n*R], [R**2, R**2])
        clouds = Clouds(0., 0., 1.e29, 8.e11, f_turb=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e24), response=1.e10)
        net = rh.hydrogen()
        w = rh.Wind(np.arange(n+1)*R, R, net, mode="cie", geometry=tube, medium=model,
                    material_face=8, cie_curve=([10., 1.e8], [0., 0.]))
        f = .1+.03*np.arange(n)+.2*(np.arange(n)>7)
        rho = .1/net.nuclei[0]
        seed = rh.CloudSeed(20.*rho*f, 3.e6, 2.e5, pressure_ratio=2.)
        start = w.initial(.1, 1.e6, 3.e6, ions=[0., 1.], clouds=seed)
        s = w.advance(start, 2.e9)
        profile = w.profile(s)
        # The closed base disturbs the innermost cells.
        assert_allclose(profile["density"][8:13], rho, rtol=2.e-10)
        assert_allclose(profile["velocity"][8:13], 3.e6, rtol=2.e-10)
        assert_allclose(profile["pressure"][8:13], w.profile(start)["pressure"][0], rtol=2.e-10)
        self.assertGreater(s.contact_radius, start.contact_radius)

    def test_eddy_and_interface_work_in_a_moving_irradiated_wind(self):
        R = 3.e18
        law = CloudTail(cooling_fraction=.98, overlap="chord", supply="interrupt")
        sizes = Sizes([1.e29, 3.e29], [.5, .5])
        model = rh.Medium(clouds=Clouds(1.e18, 2.e6, sizes, 8.e11, law=law),
                          layers=2, exchange_depth=.15, skin_heat=.01, cloud_floor=100.,
                          source_fraction=.25, response=1./3., displacement=rh.Displacement(1.e24),
                          turbulence=Cascade(.1, R/4., mixing=.2, separate_wakes=True), wake=Wake(),
                          implicit=True, internal=rh.CloudTurbulence(3.e5))
        w = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), medium=model,
                    mass=1.e19, power=1.e34, photons=1.e43)
        seed = rh.CloudSeed(1.e-23, velocity=5.e6, temperature=500., pressure_ratio=1.5)
        s = w.initial(.1, 1.e6, 2.e7, ions=[0., 1.], clouds=seed, eddies=(1.e6, R/5.))
        end = w.advance(s, 1.e9)
        a = w.phases(end)
        self.assertGreater(abs(a["cloud_pressure_ratio"]-1.).max(), .1)
        self.assertGreater((a["flux"][:,2,0]-a["flux"][:,1,0]).max(), 0.)
        assert_allclose((a["mass"]/a["density"]).sum(1), w.grid(end).volume, rtol=1.e-13)
        ledger = w.transfers(end)
        for field in ("growth", "shedding", "internal_drive", "internal_shed"):
            self.assertGreater(ledger[field], 0.)
        residual = w.residuals(end)
        for i, field in enumerate(("mass", "momentum", "energy")):
            assert_allclose(residual[field]/s.initial[i], 0., atol=2.e-12)
        assert_allclose(residual["turbulent_energy"]/s.initial[2], 0., atol=2.e-12)
        assert_allclose(residual["internal_energy"]/ledger["internal_seed"], 0., atol=2.e-12)
        assert_allclose(residual["photons"]/(1.+end.photons.sum(0)), 0., atol=2.e-12)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.npz"
            w.save(end, path)
            assert_array_equal(w.resume(path).medium.cloud_V, end.medium.cloud_V)

    def test_pressure_wave_and_drift_cutoff(self):
        a = np.array([.3, .7])
        c2 = np.array([1., .01])
        tau, nu = .2, .01
        C = a@c2
        for k in [.1, 1., 10.]:
            modes = compression.pressure_block(np.zeros(2), a, c2, nu, k, np.array([tau]))
            growth = -1j*k*modes
            roots = np.roots([a[0]*tau, 1.+a[0]*tau*nu*k*k, (nu+tau*C)*k*k, C*k*k])
            for root in [*roots, 0., -nu*k*k]:
                self.assertLess(min(abs(growth-root)), 1.e-11)
        for D in [0., .01]:
            for slip in [-1., .5, 2.]:
                k = 1.1*np.sqrt(C/a[0])/nu
                modes = compression.pressure_block(np.array([0., slip]), a, c2, nu, k, np.array([tau]), D)
                self.assertLess(modes.imag.max(), 1.e-12)


if __name__=="__main__": unittest.main()
