"""Stiff cloud tests with independent isobaric energy and charge balances."""

from functools import partial
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma as grain_elements
from rincewind import dust
from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, matter, plasma, reactions, stiff
from rincewind.radiation.atoms import EV, K_B


@partial(jax.jit, static_argnames="opt")
def react(p, opt, s, dt):
    """Isolate one chemical step and keep its energy and photon budgets."""
    U, y, extra, light, _, budget, cost, error, _, ok = reactions.apply(
        p, opt, p.grid, p.chords, s.U, s.ions, s.medium, dt, p.history[1][0, 2:],
        s.flux, None)
    return s._replace(U=U, ions=y, medium=extra, flux=light.flux, energy=s.energy+budget,
                      floor_heat=s.floor_heat+cost, photons=s.photons+dt*light.photons), error, ok


class ImplicitTests(unittest.TestCase):
    def step(self, w, s, dt):
        b, error, ok = react(w.inputs, w.options, s, dt)
        self.assertTrue(ok)
        self.assertLessEqual(error, w.options.field_tol)
        residual = w.residuals(b)
        assert_allclose(residual["energy"]/s.initial[2], 0., atol=1.e-13)
        assert_allclose(residual["photons"]/(1.+b.photons.sum(0)), 0., atol=1.e-13)
        return b

    def opaque_cloud(self, x):
        # All photons are at threshold. Enthalpy and n_H are constant.
        # Trapped recombination light gives dx/dt = alpha_B n_H (xeq^2 - x^2).
        E, alpha, trapped = 13.598, 4.e-13, .4
        eq, nH, r = .4, 1.e4, 1.e16
        rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[2., 9.],
                     impact=np.zeros((2, 2)), sigma=[[1.e-12], [0.]],
                     threshold=[E, 0.], energy=[E], recombination=[[0., alpha]]*2)
        emission = alpha*E*EV*np.array([[[0., 0.], [trapped, 1.]]]*2)
        net = plasma(rates, emission)
        mass = (4.*np.pi/3.)*r**3*nH/net.nuclei[0]
        model = Medium(clouds=Clouds(0., 0., mass, 1.e12), cloud_ions=(1.-x, x), implicit=True)
        k = alpha*(1.-trapped)*nH
        # A sphere absorbs its projected area times the scalar photon flux.
        flux = (4./3.)*r*nH*k*eq**2
        R = 3.e18
        w = Wind(np.linspace(0., 2.*R, 5), R, net, medium=model, annuli=4,
                 field_tol=1.e-8, background=flux/(4.*np.pi))
        hot = .01
        s = w.initial(hot, .5e4*nH*(1.+x)/hot, ions=[0., 1.],
                      clouds=CloudSeed(1.e-34, temperature=1.e4))
        dt = 100./(k*eq)
        q = w.phases(self.step(w, s, dt))
        a = x + dt*k*eq**2
        root = 2.*a/(1.+np.sqrt(1.+4.*dt*k*a))
        assert_allclose(q["fractions"][:, 1, 1], root, rtol=1.e-7)
        assert_allclose(q["temperature"][:, 1], 1.e4*(1.+x)/(1.+root), rtol=1.e-7)
        return w, s, k, eq

    def test_recombining_opaque_skin(self):
        self.opaque_cloud(.997)

    def test_graphite_recombination(self):
        # A photon at the C threshold, with transparent H and grains.
        net = grain_elements(np.array([EV]))
        sigma = np.zeros_like(net.sigma)
        sigma[2, 0] = 1.e-20
        net = net._replace(sigma=sigma)
        x = (net.electrons == 0.).astype(float)
        x[:4] = [.999, .001, .4, .6]
        k = np.zeros((1, 2, 1))
        base = dust.mixture(net, sizes=2, mixing=True, sticking=0., cooling=0.,
                            optics=([1.e-5], k, k, k))
        for background, heat in [(0., 0.), (0., .3), (1.e8/(4.*np.pi), 0.)]:
            grains = dust.charged(base, net, neutral=0., ion=.01, return_neutral=1.,
                                  hydrogen=1., gas_heat=heat)
            model = Medium(dust=grains, clouds=Clouds(0., 0., 1.e28, 1.e10),
                           cloud_ions=tuple(x), implicit=True)
            w = Wind([0., 1.e20, 2.e20], 1.e20, net, medium=model,
                     self_light=False, background=background)
            s = w.initial(10., 1.e4, ions=net.electrons == 0.,
                          clouds=CloudSeed(1.e-24, temperature=100.))
            q = w.phases(s)
            g = dust.GrainState(q["dust_mass"], q["grain_count"])
            _, collisions = jax.jit(dust.impacts)(
                grains, net, q["ions"], g, q["nH"], q["temperature"], q["flux"])
            rate = collisions[:, 1].sum(-1)
            dt = float(100./rate.max())
            b = self.step(w, s, dt)
            end = w.phases(b)
            # Backward Euler on C+ and H+ at fixed encounter rates.
            released = 0.
            for i, ratio in ((3, 1.), (1, np.sqrt(12.))):
                up = end["flux"][:, 1, 0]*sigma[i-1, 0]
                down = ratio*rate
                total = q["ions"][:, 1, i-1:i+1].sum(-1)
                uptake = .01*down if i == 3 else 0.
                expected = (q["ions"][:, 1, i]+dt*up*total)/(1.+dt*(up+down+dt*up*uptake))
                assert_allclose(end["ions"][:, 1, i], expected)
                assert_allclose(end["ions"][:, 1, i-1], total-expected*(1.+dt*uptake))
                events = dt*down*expected
                if background and i == 3:
                    self.assertTrue(np.all(events > total))  # repeated ionization
                released += events.sum()*net.binding[i]
            assert_allclose(end["elements"], q["elements"])
            assert_allclose(w.transfers(b)["infrared"], (1.-heat)*released)

    def test_illuminated_graphite_on_first_step(self):
        net = grain_elements(np.array([12.*EV]))
        x = (net.electrons == 0.).astype(float)
        x[2:4] = .4, .6
        base = dust.mixture(net, sizes=2, cooling=0., pe=0., sticking=(1., 0.))
        grains = dust.charged(base, net, neutral=0., ion=0., return_neutral=1.)
        model = Medium(dust=grains, clouds=Clouds(0., 0., 1.e22, 1.e10),
                       cloud_ions=tuple(x), implicit=True)
        w = Wind([0., 1.e17, 2.e17], 1.e17, net, medium=model,
                 self_light=False, background=1.e10/(4.*np.pi))
        s = w.initial(10., 1.e4, ions=net.electrons == 0.,
                      clouds=CloudSeed(1.e-24, temperature=100.))
        q = w.phases(s)
        g = dust.GrainState(q["dust_mass"], q["grain_count"])
        def rate(flux):
            _, k = jax.jit(dust.impacts)(grains, net, q["ions"], g, q["nH"], q["temperature"], flux)
            return k[:, 1].sum(-1)

        dark = rate(q["flux"])
        dt = float(.01/dark.max())
        end = w.phases(self.step(w, s, dt))
        lit = rate(end["flux"])
        self.assertTrue(np.all(lit < .001*dark))
        assert_allclose(end["ions"][:, 1, 3], q["ions"][:, 1, 3]/(1.+dt*lit))
        assert_allclose(end["dust_mass"][:, 1], q["dust_mass"][:, 1])
        assert_allclose(end["elements"], q["elements"])

    def test_isothermal_launch(self):
        # Inject 0.5% of the old cold mass at 100 times its temperature.
        # Tune transparent radiation so the final reservoir emits exactly
        # the incoming EXCESS enthalpy. A fully split step would heat the
        # old clouds by 49% and then reject the balancing cooling transient.
        radius, dt, n, T = 1.e18, 1.e9, 1.e3, 100.
        x, ratio, mass = .5, .005, 1.e28
        rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[1., 9.],
                     impact=np.zeros((2,2)), recombination=np.zeros((2,2)),
                     threshold=[13.6,0.], energy=[20.], sigma=[[0.],[0.]])
        excess = 2.5*K_B*T*(1+x)*99.
        photons = np.zeros((2,2,2))
        photons[:,0,-1] = ratio/(1+ratio)*excess/(dt*x*(1-x)*n)
        net = plasma(rates, photons)
        theta = K_B*(T*100.)*net.nuclei[0]*(1+x)
        src = Clouds(mass*ratio/dt, 0., 1.e27, theta, f_mix=0.,f_cool=0.,c_drag=0.)
        model = Medium(clouds=src,cloud_ions=(1-x,x),implicit=True, source_fraction=.01)
        w = Wind([0.,radius,2.*radius], radius, net, medium=model, self_light=False)
        volume = np.asarray(w.inputs.grid.volume)
        cold = CloudSeed(np.array([0.,mass])/volume,temperature=T)
        s = w.initial(n*(1+x)*T/1.e6,1.e6,ions=[1.,0.],clouds=cold)
        b = w.advance(s,dt)
        self.assertEqual(b.steps,1)
        q = w.phases(b)
        assert_allclose(q['temperature'][1,1],T,rtol=2.e-8)
        assert_allclose(q['mass'][1,1],(1+ratio)*mass)
        assert_allclose(b.energy[0],excess*net.nuclei[0]*mass*ratio,rtol=2.e-8)
        self.assertLess(abs(w.residuals(b)['energy'])/b.energy[0],1.e-8)
        self.assertEqual(b.floor_heat,0.)

        # A population just below the remnant cutoff returns all of the
        # supplied energy to the gas, including the deferred launch heat.
        cold = s.medium.cold.at[0, 1, 4].multiply(101.)
        tiny = s._replace(medium=s.medium._replace(cold=cold))
        end = w.advance(tiny, dt)
        self.assertEqual(end.medium.cold[..., 0].sum(), 0.)
        self.assertLess(abs(w.residuals(end)["energy"])/end.source[2], 1.e-8)

    def test_opaque_illuminated_hydrogen(self):
        x = .38
        w, s, k, eq = self.opaque_cloud(x)
        exact = eq*np.tanh(1.+np.arctanh(x/eq))
        errors = []
        for count in (4, 16):
            b = s
            for _ in range(count):
                b, error, ok = react(w.inputs, w.options, b, 1./(count*k*eq))
                self.assertTrue(ok and error <= w.options.field_tol)
            errors.append(abs(w.phases(b)["fractions"][0, 1, 1]-exact))
        self.assertLess(errors[1], .35*errors[0])

    def test_isobaric_grain_equilibration(self):
        # Transparent clouds in an isotropic field. Only grain collisions
        # cool the gas. Increase the rate to make the step very stiff.
        net = grain_elements([20.*EV])
        k = np.full((1, 2, 1), 1.e4)
        optics = dust.Optics(np.array([1.e-5]), k, k, 0.*k)
        grains = dust.mixture(net, sizes=2, optics=optics, cooling=1000.,
                              pe=0., sputter=0., sticking=0.)
        model = Medium(clouds=Clouds(0., 0., 1.e15, 1.e11), dust=grains, implicit=True)
        R, flux = 1.e15, 3.e9
        w = Wind(np.linspace(0., 2.*R, 5), R, net, medium=model, annuli=4,
                 field_tol=1.e-8, background=flux/(4.*np.pi))
        s = w.initial(1., 1.e6, ions=1.*(net.electrons == 0.),
                      clouds=CloudSeed(1.e-25, temperature=100.))
        a = matter.phases(w.inputs.grid, s.U, s.ions, s.medium, model.layers)
        solids = matter.unpack(net, a.material[0, 1])[1]
        power = dust.opacities(grains, solids).absorption*flux*net.photon
        eq = dust.temperature(grains, solids, power.sum())
        dt = 2.e12
        q = w.phases(self.step(w, s, dt))
        T = q["temperature"][0, 1]
        self.assertGreater(T, eq)
        self.assertLess(T, 1.002*eq)
        assert_allclose(T*q["density"][0, 1], 100.*a.density[0, 1], rtol=1.e-8)

    def test_keep_thin_skins_of_populated_streams(self):
        mass = np.array([[1., 1.e-5, 1.e-15, 1.e-12, 1.e-22]])
        model = Medium(layers=2, cloud_trace=1.e-8)
        assert_allclose(stiff.weights(mass, model), [[1., 1., 1., 1.e-4, 1.e-4]])

    def test_rapid_exchange_preserves_free_electrons(self):
        # Equal transfer rates and binding energies give constant electron
        # count and thermal energy. The charge contrast decays exponentially.
        from test_radhydro_charge import inputs

        rates = inputs()
        rates["threshold"][2] = rates["threshold"][0]
        k, nH, h, he = 1.e-9, 1.e4, .1, .11
        up = np.zeros((2, 5, 2))
        up[:, 2, 0] = k
        rates.update(cx_ion=up, cx_rec=np.roll(up, 1, axis=1))
        net = plasma(rates, np.zeros((2, 5, 2)))
        w = Wind([0., 1.e17, 2.e17], 1.e17, net, medium=Medium(implicit=True))
        s = w.initial(nH, 1.e5, ions=[1.-h, h, 1.-he, he, 0.])
        dt = 1.e6/(k*nH)
        q = w.phases(self.step(w, s, dt))
        eq = (h+.1*he)/1.1
        target = eq+(h-eq)/(1.+1.1*k*nH*dt)
        assert_allclose(q["fractions"][:, 0, 1], target, rtol=1.e-9)
        assert_allclose(q["ne"][:, 0], nH*(h+.1*he), rtol=1.e-9)
        assert_allclose(q["temperature"][:, 0], 1.e5, rtol=1.e-9)
