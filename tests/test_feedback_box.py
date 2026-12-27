"""Two independent reductions of the cloud and turbulence source equations."""

import unittest

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from examples.cloud_wakes import encounter, evolve, pulse, trace_mass
from rincewind.clouds import Clouds, Sizes
from rincewind.feedback import Wake


def reference(xi):
    """Evolve slip and thermal energy directly in the center-of-mass frame."""
    def rhs(t, y):
        mass, w, E, K, moment = y[:5]
        hot = 1.1-mass
        radius = (9.*mass/E)**(1./3.)
        chi = 100.*E/(.9*hot)
        k = K/hot
        L = moment/K if K > 0. else radius
        speed = np.hypot(.1*w, .5*np.sqrt(2.*k)*min(1., radius/L)**(1./3.))
        Da = radius*.1*xi*hot/speed
        shed = 6.*mass*speed/(np.sqrt(chi)*radius)
        grow = shed*min(Da**.5, Da**.25)
        ram = (3./16.)*mass*w*abs(w)/(chi*radius)
        source = .5*(ram*w + .5*shed*w**2)
        decay = 1.25*hot*(2.*k)**1.5/L
        enthalpy = (5./3.)*E/hot
        return [grow-shed, -(grow*w+ram)/mass-(shed*w+ram)/hot,
                .015*shed-enthalpy*grow+source+decay, source-grow*k-decay,
                source*radius-L*(grow*k+decay), grow, shed, source, decay, grow*k,
                grow*(enthalpy-.015+k+.5*w**2)]

    initial = [.1, 1., .9] + [0.]*8
    sol = solve_ivp(rhs, [0., 100.], initial, rtol=2.e-11, atol=1.e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1]


class CloudFeedback(unittest.TestCase):
    def test_rare_wakes_can_reverse_net_growth(self):
        # Identical clouds in three boxes. Compare uniform eddies with all
        # the same energy concentrated in 1% of the volume at the same L.
        f = .01
        volume = jnp.full(3, 1.e6*4*jnp.pi/3)
        model = Clouds(0., 0., 1.e-4, .006)
        K = .5*.02**2*jnp.array([1., 1./f, 0.])
        gas = jnp.tile(jnp.array([1., 0., .9, 1.]), (3, 1)).at[:, 2].add(K)
        cold = jnp.tile(jnp.array([.1, 0., .0015, 0., 1000.]), (3, 1))
        KL = jnp.column_stack((K, K))
        _, _, _, ledger, _ = evolve(model, Wake(), gas, cold, KL, volume, 25., 1.e-5, 1)
        grow, loss = np.ravel(ledger.grow), np.ravel(ledger.loss)
        np.testing.assert_allclose(grow[:2]/loss[:2], [4.**.25, .4**.5], rtol=1.e-5)
        np.testing.assert_allclose(f*loss[1]/loss[0], f**.5, rtol=1.e-5)
        self.assertEqual(grow[2]+loss[2], 0.)

    def test_recovery_during_decay(self):
        xi = (.18, .21958, .4)
        mass = pulse(xi)
        t = np.linspace(0., 10., len(mass)+1)[1:]
        np.testing.assert_allclose(mass, trace_mass(xi, t), rtol=2.e-4)
        # All start by losing mass. Two recover before losing more than about 90%.
        self.assertLess(mass[-1, 0], .05)
        self.assertAlmostEqual(mass[:, 1].min(), .10, places=4)
        self.assertAlmostEqual(t[mass[:, 1].argmin()], 6.60, delta=.02)
        self.assertGreater(mass[-1, 2], 1.)

    def test_recoiling_clouds(self):
        target = np.stack([reference(x) for x in (.3, 10.)], axis=1)
        errors = []
        for steps in (256, 512):
            hot, cold, KL, ledger, heat = encounter(steps=steps)
            M, P, E, _ = np.asarray(hot[-1]).T
            m, p = np.asarray(cold[-1, :, :2]).T
            K, moment = np.asarray(KL[-1]).T
            state = np.array([m, P/M-p/m, E-K-.5*P**2/M, K, moment,
                              ledger.grow.sum(0), ledger.loss.sum(0), ledger.wake_energy.sum(0),
                              heat.sum(0), ledger.dropout.sum(0), ledger.radiation.sum(0)])
            errors.append(np.max(abs(state/target-1.)))
            totals = np.array(hot+cold[..., :4])
            totals[..., 2] += np.cumsum(ledger.radiation, axis=0)
            np.testing.assert_allclose(totals/[1.1, 1., 1.4015, 1.], 1., rtol=2.e-14)
            np.testing.assert_allclose(KL[..., 0], np.cumsum(
                ledger.wake_energy-heat-ledger.dropout, axis=0), atol=1.e-16)
        self.assertLess(errors[1], .30*errors[0])
        self.assertLess(errors[1], 1.e-4)
        # Isolate the return path from energy storage to mass exchange.
        _, control, _, _, _ = encounter(Wake(entrainment=0.))
        slow, fast = m/control[-1, :, 0]
        self.assertLess(slow, .9)
        self.assertGreater(fast, 1.18)

    def test_counterstreams_stir_comoving_clouds(self):
        # Two equal streams give the gas equal and opposite impulses.
        sizes = Sizes((1.e-4, 1.e-4, 1.e-5), (.45, .45, .1))
        model = Clouds(0., 0., sizes, .006)
        volume = jnp.array([1.e6*4*jnp.pi/3])
        gas = jnp.array([[1., 0., .9, 1.]])
        m, v = .1*jnp.array(sizes.weights), jnp.array([-1., 1., 0.])
        cold = jnp.column_stack((m, m*v, m*(.015+.5*v**2), 0.*m, m/jnp.array(sizes.masses)))
        masses = []
        for b, n in ((0., 128), (.5, 128), (.5, 256)):
            h, c, _, ledger, _ = evolve(model, Wake(entrainment=b), gas, cold[:, None],
                                         jnp.zeros((1, 2)), volume, 1., 10., n)
            np.testing.assert_allclose(h[..., 1], 0., atol=1.e-15)
            np.testing.assert_allclose(c[:, 2, :, 1], 0., atol=1.e-15)
            self.assertGreater(float(ledger.wake_energy.sum()), 0.)
            masses.append(float(c[-1, 2, 0, 0]/m[2]))
        self.assertAlmostEqual(masses[0], 1., delta=1.e-10)
        self.assertGreater(masses[2], 1.4)
        self.assertAlmostEqual(masses[1], masses[2], delta=1.e-4)
