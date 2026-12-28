"""Opening probability, silhouette of the fragments and conservation."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared
from rincewind.radhydro import families, layers


def model():
    clouds = Clouds(0., 0., Sizes([8.e28, 1.e28], [1., 0.]), 1.e12, law=CloudTail())
    return rh.Medium(clouds=clouds, layers=2, implicit=True, response=.35,
                     cloud_advection="linear", internal=rh.CloudTurbulence(1.e6),
                     breakup=rh.FamilyBreakup(start=1.e7))


class TestFamilies(unittest.TestCase):
    def test_requirements(self):
        for indices in (((0, 0),), ((0, 1), (1, 2)), ((-1, 0),), ((1., 2.),)):
            with self.assertRaises(ValueError):
                rh.FamilyBreakup(indices)
        m = model()
        for pair in ((0, 2), (1, 0)):
            with self.assertRaises(ValueError):
                replace(m, breakup=rh.FamilyBreakup((pair,)))
        with self.assertRaises(ValueError):
            replace(m, internal=None)

    def test_separation_history(self):
        x = np.geomspace(1.e-11, 100., 105)
        full, opened = families.probabilities(0., x)
        one, compact = families.probabilities(0., .37*x)
        two, final = families.probabilities(compact, .63*x)
        assert_allclose(one+(1.-one)*two, full, rtol=2.e-12)
        assert_allclose(final, opened, rtol=2.e-13)
        self.assertTrue(np.all((full > 0.) & (full <= 1.)))
        self.assertTrue(np.all(full <= .5*x*x))
        assert_allclose(full[0], .5*x[0]**2, rtol=1.e-10)
        assert_allclose(full[-1], 1.)

    def test_opening_during_decay(self):
        sigma = 1.e5
        sizes = Sizes([8.e24, 1.e24], [1., 0.])
        clouds = Clouds(0., 0., sizes, 1.e10, f_mix=0., f_cool=0., step_fraction=.5)
        m = rh.Medium(clouds=clouds, cloud_ions=(1., 0.), interface_light=False,
                      internal=rh.CloudTurbulence(sigma), breakup=rh.FamilyBreakup())
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen([15., 20.]),
                    medium=m, self_light=False, annuli=4, change=.5)
        seed = rh.CloudSeed([[1.e-25], [0.]], 0., 100.)
        initial = w.initial(3., 500., 0., ions=[1., 0.], clouds=seed)

        # At rest, decay heats the neutral cloud at constant total pressure
        # and radius. Integrate sigma = sigma0 / (1 + a*t/end).
        end = float(w.phases(initial)["cloud_radius"][0, 0])/sigma
        a = np.sqrt(3.)/2.
        x = 1.67834699001666*np.sqrt(2.)*np.log1p(a)/(.875*a)
        surviving = (1.+x)*np.exp(-x)
        errors = []
        for n in (16, 32):
            s = initial
            for k in range(1, n+1):
                s = w.advance(s, k*end/n)
            self.assertEqual(int(s.steps), n)
            fraction = s.medium.cold[0, :, 0]/initial.medium.cold[0, :, 0]
            K = s.medium.cloud_K[0].sum(-1)/initial.medium.cloud_K[0].sum(-1)
            assert_allclose(K, fraction/(1.+a)**2, rtol=2.e-12)
            errors.append(np.max(np.abs(fraction-surviving)))
        assert_allclose(s.medium.opening[0]/initial.medium.cold[0, :, 4],
                        x*np.exp(-x), atol=5.e-5)
        self.assertLess(errors[1], 5.e-5)
        self.assertAlmostEqual(errors[0]/errors[1], 4., delta=.1)

    def wind(self):
        R = 1.e18
        w = rh.Wind(np.linspace(.1*R, 2.*R, 5), R, rh.hydrogen([15., 20.]),
                    medium=model(), photons=1.e43, geometry=Flared(R, 6.*R), tube=4)
        seed = rh.CloudSeed([[1.e-24], [0.]], 1.e6, 1.e3)
        return w, w.initial(.3, 2.e6, 3.e7, ions=[0., 1.], clouds=seed)

    def test_area_and_daughter_radius(self):
        w, s = self.wind()
        m = w.options.medium
        step = jax.jit(families.advance, static_argnames="model")

        def advance(t):
            return step(w.grid(s), s.U, s.ions, s.medium, m, 0., t)

        compact = advance(m.breakup.start)[0]
        assert_array_equal(compact.cold, s.medium.cold)
        R = w.phases(s)["cloud_radius"][0]
        t = m.breakup.start + (.875*R[0])/(np.sqrt(2.)*1.e6)
        new, splits, loss, _ = advance(t)
        assert_allclose(loss, 0.)
        p = w.phases(s._replace(medium=new))
        assert_allclose(new.cold[:, :, :4].sum(0), s.medium.cold[0, :, :4])
        assert_allclose(new.cold[:, :, 5:].sum(0), s.medium.cold[0, :, 5:])
        assert_allclose(new.cloud_V.sum(0), s.medium.cloud_V[0])
        assert_allclose(new.cloud_K.sum(0), s.medium.cloud_K[0])
        assert_allclose(p["cloud_radius"], np.stack((R, R/2.)))
        exposed = splits[0]/(7.*s.medium.cold[0, :, 4])
        assert_allclose(new.surface.sum(0)/s.medium.surface[0], 1.+exposed)
        assert_allclose(exposed, .5, atol=1.e-13)

        # Transparent clouds absorb in proportion to mass. Opaque clouds
        # intercept photons in proportion to total projected area.
        radius = p["cloud_radius"][:, 0]/R[0]
        chords = layers.geometry(m.layers)
        depth = np.ones((len(m.layers), 2))*[1.e-9, 1.e6]
        eta = [layers.transfer(chords, a*depth, np.zeros_like(depth)).eta for a in radius]
        effective = [np.asarray(m.layers) @ weight for weight in eta]
        assert_allclose(.5*(1.+effective[1]/effective[0]), [1., 1.5], rtol=1.e-7)

    def test_transport_and_restart(self):
        w, start = self.wind()
        mid = w.advance(start, 2.e8)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"family.npz"
            w.save(mid, path)
            restored = w.resume(path)
        end = w.advance(mid, 7.e8)
        replay = w.advance(restored, 7.e8)
        for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(replay)):
            assert_array_equal(a, b)
        p = w.phases(end)
        self.assertTrue(np.all(p["cloud_opening_count"] <= end.medium.cold[..., 4]))
        self.assertGreater(end.medium.cold[1, :, 0].sum(), 0.)
        b = w.transfers(end)
        self.assertGreater(b["splits"], 0.)
        self.assertGreater(b["projection_loss"], 0.)
        r = w.residuals(end)
        for k, a in zip(("mass", "momentum", "energy"), start.initial[:3]):
            assert_allclose(r[k]/a, 0., atol=2.e-12)
        assert_allclose(r["internal_energy"]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/(1.+end.photons.sum(0)), 0., atol=2.e-12)
