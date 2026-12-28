"""Mechanical backreaction of fast ions and replenishment from the core."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.radhydro import beam, interior
from rincewind.radiation.atoms import M_H
from test_interface_cx import network, table


class BeamTests(unittest.TestCase):
    def test_maxwellian(self):
        # Undo flux weighting. The single-component variance is unity.
        slip = np.array([0., 1.e-9, .5, 3., -5., 40., -200.])
        v, weight, mu, mu2 = beam.sample(slip, np.ones_like(slip), 24)
        assert_allclose((weight/v).sum(-1), 1., rtol=3.e-5)
        assert_allclose((weight*mu).sum(-1), slip, rtol=3.e-5)
        assert_allclose((weight*mu2*v).sum(-1), 1.+slip**2, rtol=3.e-5)
        assert_allclose((weight*(1.-mu2)*v).sum(-1), 2., rtol=3.e-5)

    def test_stop_threshold(self):
        # At zero slip a sphere samples a Maxwellian weighted by speed.
        # The fraction above t is exp(-t²/2) * (1+t²/2).
        t = np.array([.2, 1.1, 1.9, 2.4])
        v, w, _, _ = beam.sample(np.zeros_like(t), np.ones_like(t), 24, threshold=t)
        mobile = (w*(v > t[:, None])).sum(-1)/w.sum(-1)
        assert_allclose(mobile, (1.+.5*t*t)*np.exp(-.5*t*t), rtol=2.e-6)

    def test_aligned_tail(self):
        # Side interception is independent of axial velocity in
        # a Maxwellian. It weights the transverse Rayleigh law by v.
        slip = np.array([0., -1.e-6, .2, -2.5, 30., -100.])
        one = np.ones_like(slip)
        v, w, mu, mu2 = beam.sample(slip, one, 24, side=one)
        norm = 4./np.sqrt(2.*np.pi)
        assert_allclose(w.sum(-1), norm)
        assert_allclose((w*v*mu).sum(-1)/norm, slip, rtol=1.e-5)
        assert_allclose((w*v**2*mu2).sum(-1)/norm, 1.+slip**2, rtol=1.e-5)
        assert_allclose((w*v**2*(1.-mu2)).sum(-1)/norm, 3., rtol=1.e-5)

    def test_unstretched_tail(self):
        from rincewind.cloud_laws import CloudTail
        from rincewind.radhydro import matter

        clouds = Clouds(0., 0., 1.e28, 1.e12, law=CloudTail(stretch=0.))
        model = rh.Medium(clouds, implicit=True, interface_cx=table(), beam=rh.Beam())
        R = 1.e19
        w = rh.Wind([0., R, 2.*R], R, network(), medium=model)
        s = w.initial(1., 3.e6, clouds=rh.CloudSeed(1.e-24, temperature=1.e4))
        extra = s.medium._replace(retained_mass=s.medium.cold[..., 0]/8.)
        g = w.grid(s)
        a = matter.phases(g, s.U, s.ions, extra, model.layers)
        args = model, a, extra, np.zeros((2, 1)), g.volume
        sphere, _ = beam.surfaces(rh.Beam(), *args)
        for geometry in ("random", "aligned"):
            area, side = beam.surfaces(rh.Beam(geometry=geometry), *args)
            # One eighth of the cloud mass gives a head of half the radius.
            self.assertEqual(area.shape, sphere.shape)
            assert_allclose(area, sphere/4.)
            if geometry == "aligned":
                assert_allclose(side, 0., atol=1.e-14)

    def test_thin_layer_renewal(self):
        layers = (.8, .19999, 1.e-5)
        law = rh.CloudTurbulence(mixing=.2)
        beam_law = rh.Beam(renewal=1., streams=(1,))
        radius = np.ones((2, 3))
        V = np.broadcast_to(layers, (2, 3, 3))
        sigma = np.ones_like(V)
        ordinary = interior.rates(law, layers, V, radius, sigma)
        rates = interior.rates(law, layers, V, radius, sigma, beam_law)
        # Equal layer densities and dispersions. Capacity per gram is
        # (area/volume) sigma / sqrt(2*pi) at the internal boundary.
        cap = 3.*sum(layers[:2])**(2./3.)/np.sqrt(2.*np.pi)
        assert_allclose(rates[0], ordinary[0])
        assert_allclose(rates[1, :, -1].sum(-1), cap)
        assert_allclose(rates.swapaxes(-2, -1), rates)
        fractions, _ = interior.fractions(rates, layers, 1.e-6)
        assert_allclose(fractions.sum(-2), 1.)
        assert_allclose(fractions @ np.array(layers), V)

    def test_core_renewal(self):
        layers = (.6, .25, .14, .01)
        V = np.array(layers)[None, None, :]
        sigma = np.array([1., 1., .1, 1.])[None, None, :]
        law = rh.CloudTurbulence(mixing=.5)
        beam_law = rh.Beam(renewal=1., renewal_from="core")
        args = law, layers, V, np.ones((1, 1)), sigma
        ordinary = np.asarray(interior.rates(*args))[0, 0]
        rates = np.asarray(interior.rates(*args, beam_law))[0, 0]
        self.assertGreater(rates[0, -1], ordinary[0, -1])
        # A quiet intermediate layer limits the direct current.
        flux = np.array([rates[:k, k:].sum() for k in (1, 2, 3)])
        cap = 3.*np.cumsum(layers)[:-1]**(2./3.)*np.array([1., .1, .1])/np.sqrt(2.*np.pi)
        self.assertTrue(np.all(flux <= cap*(1.+1.e-12)))
        assert_allclose(np.max(flux/cap), 1.)
        assert_allclose(rates, rates.T)
        assert_allclose(rates[1:3], ordinary[1:3])

    def test_exposure(self):
        x = beam.face_neutral(7., 3., 5., 8., 1., .2)
        ne = 12.-x
        assert_allclose(x*(8.+ne), (10.-x)*ne*.2)
        # Never make extra neutral atoms, even with no light.
        assert_allclose(beam.face_neutral(7., 3., 5., 0., 0., 1.), 7.)
        assert_allclose(beam.face_neutral(7., 3., 5., 0., 0., 0.), 7.)

    def test_options(self):
        for opts in (dict(face='cloud'), dict(oxygen_return=1.01), dict(path_nodes=0),
                     dict(speed_nodes=1.5), dict(coulomb_log=np.inf), dict(streams=(-1,)),
                     dict(renewal=1.01), dict(geometry="flat"), dict(electron_heat=1.2),
                     dict(renewal_from="wind")):
            with self.assertRaises(ValueError):
                rh.Beam(**opts)

    def test_helium(self):
        # A cold beam incident on an opaque, charged target. Both
        # helium charges should arrive with all their mass and energy.
        one = np.ones((1, 1))
        slip = -1.e7*one
        opaque = 1.e22*one
        target = beam.Target(1.e4*one, opaque, 0.*one,
                             np.stack((opaque, opaque, 0.*one), axis=-1))
        numbers = np.array([[[1., 2.]]])
        law = rh.Beam(helium=True)
        result = beam.helium(law, None, target, slip, 0.*one, 0.*one,
                             1./abs(slip), 0.*one, None, numbers, 4.*M_H)
        assert_allclose(result.deposited, numbers)
        assert_allclose(result.mass, 12.*M_H)
        assert_allclose(result.impulse, result.mass*slip)
        assert_allclose(result.energy, result.mass*slip**2/2.)

    def test_coupled_wind(self):
        net = network()
        clouds = Clouds(0., 0., 1.e28, 1.e12, f_mix=0., f_cool=0., c_drag=.1)
        law = rh.Beam(proton_return=.8, oxygen_return=.3, split_speed=True,
                      renewal=1., surface_response=True, electron_heat=1.)
        model = rh.Medium(clouds, layers=2, interface_cx=table(), beam=law,
                          implicit=True, interface_light=False,
                          internal=rh.CloudTurbulence(dispersion=1.e5, mixing=.8),
                          turbulence=Cascade(), response=1./3., displacement=rh.Displacement(1.e22))
        R = 1.e19
        w = rh.Wind([0., R, 2.*R], R, net, medium=model, field_tol=1.e-9)
        hot = np.zeros(11)
        hot[[1, 10]] = 1.
        seed = rh.CloudSeed(1.e-24, 2.e7, 1.e4)
        first = w.initial(1., 3.e6, -3.e7, ions=hot, clouds=seed, eddies=(1.e6, 1.e17))
        # At equal density and pressure, V_skin/A changes the
        # response time in proportion to the volume fraction.
        duration = rh.cloud_checks(w, first)["response_time"]
        lag = w.phases(first)["beam_response_time"]
        assert_allclose(lag.T, .25*duration, rtol=1.e-12)
        end = w.advance(first, 1.e8)
        b = w.transfers(end)
        self.assertGreater(b['beam_mass'], 0.)
        self.assertGreater(b['beam_heat'], b['beam_electron_heat'])
        self.assertGreater(b['beam_electron_heat'], 0.)
        # The compensating electron flow includes stopped ions and
        # net donors. H deposited as neutral replaces one lost donor.
        expected = (b['beam_hydrogen_stopped']+b['beam_hydrogen_returned']
                    +b['beam_oxygen_stopped'] @ np.arange(5, 9)+b['cx_captures'].sum())
        assert_allclose(b['beam_electrons'], expected)
        self.assertLess(b['beam_impulse'], 0.)
        self.assertGreater(b['beam_hydrogen_returned'], 0.)
        self.assertGreater(b['cx_photons'][1], 0.)
        q = w.phases(end)
        self.assertTrue(np.all(q['cx_axial_variance'] >= 0.))
        self.assertTrue(np.all(q['cx_perp_variance'] >= 0.))
        errors = w.residuals(end)
        for k in ('mass', 'wind', 'element_mass'):
            assert_allclose(errors[k]/first.initial[0], 0., atol=1.e-11)
        for k in ('energy', 'turbulent_energy', 'internal_energy'):
            assert_allclose(errors[k]/first.initial[2], 0., atol=1.e-11)
        assert_allclose(errors['momentum']/(first.initial[0]*5.e7), 0., atol=1.e-11)
        with TemporaryDirectory() as d:
            path = Path(d)/'beam.npz'
            w.save(end, path)
            assert_allclose(w.resume(path).medium.beam_total, end.medium.beam_total)
            other = rh.Wind([0., R, 2.*R], R, net, medium=replace(model, beam=None))
            with self.assertRaises(ValueError):
                other.resume(path)
