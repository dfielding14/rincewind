"""Follow molecular nuclei from dissolving clouds into the wind and back."""

from types import SimpleNamespace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.geometry import Flared
from rincewind.radhydro import (CloudSeed, Medium, Molecular, Wind, capture, charge,
                                hydrogen, inflow, interface, rotation)
from rincewind.radiation.atoms import K_B, M_H


class MolecularTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        R = 3.e18
        # At 100 K, pairing 80% of neutral H leaves 0.6 particles per nucleus.
        clouds = Clouds(1.e22, 1.e6, 1.e30, .6*K_B*100./M_H, f_mix=0., c_drag=0.)
        medium = Medium(clouds=clouds, turbulence=Cascade(.1, R/10),
                        molecular=Molecular(fraction=.8), implicit=True)
        cls.wind = Wind([0., R, 1.7*R, 3.*R], R, hydrogen([16., 22.]),
                        geometry=Flared(R, 2.*R, 1.), tube=4, medium=medium,
                        mass=1.e22, power=1.e37, photons=1.e42, self_light=False)
        s = cls.wind.initial(1., 2.e6, 3.e7, ions=[0., 1.], eddies=(2.e6, R/8),
                             clouds=CloudSeed([1.e-25, 2.e-25, 1.e-25], 1.e6, 100.))
        # Split the seed into remnants below 1% of the launch mass.
        cold = s.medium.cold.at[..., 4].multiply(200.)
        cls.start = s._replace(medium=s.medium._replace(cold=cold))

    def test_atomic_halo_inflow_with_molecular_table(self):
        # The halo supplies atomic gas even if the wind transports H₂.
        T = np.array([1.e4, 1.e5, 1.e6])
        atomic = inflow._cie(hydrogen([16., 22.]), T)
        extended = inflow._cie(self.wind.inputs.plasma, T)
        assert_allclose(extended, atomic, rtol=2.e-14)

    def test_capture_path_preserves_molecular_binding(self):
        # Use two neutral atomic H knots with no ionization energy.
        T = np.array([100., 1000.])
        theta = K_B*T/M_H
        zero = np.zeros((2, 1))
        table = capture.Curve(np.log10(T), theta[:, None], zero, zero, zero, zero)
        p = self.wind.inputs
        p = p._replace(medium=p.medium._replace(capture=table))

        # Mix equal masses. The cold donor has 80% of its H nuclei paired.
        s = SimpleNamespace(passive_hot=np.array([[1., 0., 0., 0.]]),
                            passive_cold=np.array([[.2, 0., .8, 0.]]),
                            M=np.ones(1), active=np.array([True]), present=np.array([True]),
                            pressure=K_B*T[1], rho=M_H, temperature=.6*theta[0],
                            temperature_ratio=theta[1]/(.6*theta[0]), slip=0.)
        _, valid, first, last, energy, *_, n_over_p = capture._mixture(
            p, self.wind.options, s, hot_fraction=.5, sputtering=True)
        self.assertTrue(valid[0])
        # The mixture has 0.8 particles per nucleus. Only the hot half
        # must cool to 100 K. No dissociation energy is charged.
        assert_allclose(energy[0], 2.5*.8*theta)
        assert_allclose(n_over_p[0], 1./(.8*K_B*T))
        assert_allclose(first-last, 2.5*.5*(theta[1]-theta[0]))

    def test_geometric_mixture_ionizes_only_unpaired_hydrogen(self):
        p = self.wind.inputs
        # A fully ionized CIE table isolates the effect of a frozen H₂
        # abundance on n_e n_p at fixed pressure and temperature.
        ions = np.zeros_like(p.medium.collisional)
        ions[:, 1] = 1.
        p = p._replace(medium=p.medium._replace(collisional=ions))
        reference = np.array([[1., 0., 0.], [.2, 0., .8]])
        T = np.array([1.e5, 1.e5])
        rates = interface._cooling(p, T, K_B*T, reference)
        self.assertGreater(rates[0], 0.)
        # At n_particles = 1, n_p = n_e = 1/2 or 0.2/(0.4+0.4).
        assert_allclose(rates[1]/rates[0], .25)

    def test_dissolution_returns_intact_molecules_before_reactions(self):
        w, s = self.wind, self.start
        q = w.phases(s)
        hot, cold = q["mass"].T
        assert_allclose(q["nH2"][:, 1], .4*q["nH"][:, 1])
        assert_allclose(q["temperature"][:, 1], 100.)
        pressure = K_B*q["temperature"]*(q["nH"]+q["ne"]-q["nH2"])
        assert_allclose(pressure[:, 1], w.profile(s)["total_pressure"])
        net = w.inputs.plasma
        assert_array_equal(net.atomic_numbers, [1])
        _, T = charge.thermal(net, q["density"], pressure, q["fractions"])
        assert_allclose(T, q["temperature"])
        binding = hot.sum()*w.inputs.plasma.binding[1] - rotation.D0*.4*cold.sum()/M_H
        assert_allclose(s.initial[4], binding, rtol=2.e-12)

        exchange = jax.jit(interface.exchange, static_argnums=1)
        U, ions, medium, lost, *_ = exchange(w.inputs, w.options, w.grid(s), s.U,
                                             s.ions, s.medium, s.time, 1.e7)
        assert_array_equal(medium.cold, 0.)
        assert_allclose(ions, np.column_stack((.2*cold, hot, .8*cold)), rtol=2.e-12)
        assert_allclose(U[:, 2].sum()+lost, s.initial[2], rtol=2.e-12)

    def test_diffuse_breakup_recapture_and_export_in_a_flared_tube(self):
        w, s = self.wind, self.start
        first = w.advance(s, 1.e7)
        t = w.transfers(first)
        assert_array_equal(first.medium.cold, 0.)
        self.assertGreater(t["h2_collisional"][0], 0.)
        assert_allclose(t["h2_export"][1], .4*first.medium.cloud_out[0]/M_H, rtol=2.e-12)
        delivered = t["h2_initial"][1]+t["h2_source"][1]-t["h2_export"][1]
        assert_allclose(t["h2_transfer"], [delivered, -delivered], rtol=2.e-12)

        # Fresh clouds capture some of the surviving diffuse molecules.
        end = w.advance(first, 2.e7)
        u = w.transfers(end)
        self.assertGreater(u["h2_transfer"][1], t["h2_transfer"][1])
        self.assertTrue(np.all(u["h2_export"] > 0.))
        assert_allclose(u["h2_source"], [0., .4*w.options.medium.clouds.mdot*end.time/M_H])
        self.assertGreater(end.photons[2].sum(), 0.)
        r = w.residuals(end)
        assert_allclose(r["h2"]/delivered, 0., atol=2.e-12)
        assert_allclose(r["mass"]/s.initial[0], 0., atol=2.e-12)
        assert_allclose(r["momentum"]/s.initial[1], 0., atol=2.e-12)
        assert_allclose(r["energy"]/s.initial[2], 0., atol=2.e-12)
        assert_allclose(r["turbulent_energy"]/u["initial_K"], 0., atol=2.e-12)
        assert_allclose(r["photons"]/end.photons[0], 0., atol=2.e-12)
