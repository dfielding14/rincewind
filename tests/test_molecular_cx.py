"""Atomic H donors compete with H₂ formation and come from H₂ breakup."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.geometry import Flared
from rincewind.radhydro import interface_cx as cx, rays
from rincewind.radiation.atoms import EV
from test_interface_cx import network, table
from test_radhydro_stiff import react


class MolecularCX(unittest.TestCase):
    def test_donor_response(self):
        # Solve independently for H I, H II and paired H nuclei. Prescribe
        # captures per H I, then pass the total count to the surface solver.
        up, down, breakup = 5., 2., 10.
        for form, paired in ((0., .7), (1., .7), (1.e5, 0.)):
            x0 = np.array([.9-paired, .1, paired])

            def populations(k):
                a = up+k
                Q = [[-a-form, down, breakup], [a, -down, 0.], [form, 0., -breakup]]
                return np.linalg.solve(np.eye(3)-Q, x0)

            base = jnp.asarray(populations(0.)[None])
            for k in (1., 1.e5, 1.e16):
                expected = populations(k)[None]
                z, retry, _ = cx._donors(1., k*expected[:, 0], up, down, None,
                                         (form, breakup), x0[None], expected, base, 1.e-9)
                self.assertFalse(retry[0])
                assert_allclose(z, expected, rtol=1.e-9)
                assert_allclose(z.sum(), 1., rtol=2.e-14)

    def test_breakup_supplies_donors(self):
        net = network()
        net.photon[0] = 12.*EV
        clouds = Clouds(0., 0., 1.e25, 1.e9, f_mix=0., f_cool=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, layers=2, implicit=True,
                          interface_cx=table(), molecular=rh.Molecular(fraction=1.))
        hot = np.zeros(11)
        hot[[1, -1]] = 1.
        dt = 1.e10
        for lw in (0., 1.e48):
            w = rh.Wind([0., 1.e19, 2.e19], 1.e19, net, medium=model,
                        photons=[lw, 0., 0.], field_tol=1.e-9)
            start = w.initial(1., 3.e6, ions=hot, clouds=rh.CloudSeed(1.e-24, 2.e7, 30.))
            end, error, ok = react(w.inputs, w.options, start, dt)
            self.assertTrue(ok)
            self.assertLessEqual(error, w.options.field_tol)
            q = w.phases(end)
            count = dt*q["cx_captures"][:, 0]
            if not lw:
                assert_allclose(count, 0.)
                assert_allclose(q["cx_column"], 0.)
                continue
            self.assertTrue(np.all(count > 0.))
            assert_allclose(q["cx_column"][:, 0],
                            model.interface_cx.column*q["fractions"][:, -1, 0], rtol=3.e-9)
            # Every donated electron reduces one oxygen charge. Only the
            # skin is ionized. Dissociation is the sole source of atoms.
            ions = q["ions"]*w.inputs.plasma.weight
            assert_allclose(ions[:, 0, 7:10].cumsum(1), count, rtol=3.e-14)
            assert_allclose(ions[:, -1, 1], count.sum(1), rtol=3.e-14)
            assert_allclose(ions[:, 1, 1], 0.)
            broken = dt*(q["h2_lw"]+q["h2_euv"]+q["h2_collisional"])
            assert_allclose(ions[:, 1:, :2].sum(-1), 2.*broken[:, 1:], rtol=3.e-14)
            # Oxygen is the only source of EUV photons in this experiment.
            self.assertGreater(q["h2_euv"].sum(), 0.)
            assert_allclose(end.photons[2, 1:].sum(), dt*q["h2_euv"].sum(), rtol=1.e-9)
            assert_allclose(end.photons[1].sum(), count.sum(), rtol=3.e-14)
            r = w.residuals(end)
            assert_allclose(r["energy"]/start.initial[2], 0., atol=3.e-14)
            assert_allclose(r["h2"]/w.transfers(end)["h2_initial"].sum(), 0., atol=3.e-14)

    def test_dusty_flared_wind_restart(self):
        # All emitted group photons come from CX. Use a large area to
        # make the resulting reduction in grain formation measurable.
        net = plasma(EV*np.array([12., 561., 654.]))
        oxygen = np.flatnonzero(net.element == 2)
        bare = network()
        net.binding[oxygen] = net.weight[oxygen]*bare.binding[2:]/bare.weight[2:]
        net.binding[1] = 13.6*EV*net.weight[1]
        hot = (net.electrons == 0.).astype(float)
        hot[[0, oxygen[0]]] = 0.
        hot[[1, oxygen[-1]]] = 1.
        R = 1.e19
        grains = dust.mixture(net, sizes=1, pe=0., cooling=0., sticking=0.)
        clouds = Clouds(0., 0., 1.e28, 1.e10, f_mix=0., f_cool=0., c_drag=0.)
        model = rh.Medium(clouds=clouds, dust=grains, implicit=True, scattering=True,
                          turbulence=Cascade(.1, R/10), molecular=rh.Molecular(fraction=.35),
                          interface_cx=table(area=300.))
        w = rh.Wind([0., R, 2.*R], R, net, geometry=Flared(R, 2.*R, 1.), tube=4,
                    medium=model, enrichment={8: 2.}, photons=[1.e47, 0., 0.])
        s = w.initial(.5, 1.e6, 4.e7, ions=hot, eddies=(1.e6, R/10),
                      clouds=rh.CloudSeed(1.e-25, 1.e7, 100.))
        a = w.advance(s, 5.e8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"combined.npz"
            w.save(a, path)
            restart = w.advance(w.resume(path), 1.e9)
        b = w.advance(a, 1.e9)
        jax.tree.map(assert_array_equal, b, restart)

        t, r = w.transfers(b), w.residuals(b)
        self.assertGreater(t["h2_formed"].sum(), 0.)
        self.assertGreater(t["h2_lw"].sum(), 0.)
        self.assertGreater(t["scattering_work"], 0.)
        self.assertTrue(np.all(t["cx_captures"] > 0.))
        assert_allclose(b.photons[1], t["cx_photons"], rtol=3.e-14)
        supply = b.photons[0]+b.photons[1]
        for key in ("mass", "element_mass", "dust_mass"):
            assert_allclose(r[key]/s.initial[0], 0., atol=2.e-12)
        assert_allclose(r["momentum"]/s.initial[1], 0., atol=2.e-12)
        assert_allclose(r["energy"]/s.initial[2], 0., atol=2.e-12)
        assert_allclose(r["turbulent_energy"]/t["initial_K"], 0., atol=2.e-12)
        # A formation count taken before the donor update exceeds
        # the actual molecule inventory gain in this experiment.
        assert_allclose(r["h2"]/t["h2_formed"].sum(), 0., atol=2.e-9)
        assert_allclose(r["photons"]/supply, 0., atol=2.e-12)
        assert_allclose(r["light_energy"]/(supply @ net.photon), 0., atol=2.e-12)
        assert_allclose(r["light_momentum"]/(supply*net.photon/rays.C), 0., atol=2.e-12)

        # A side-on ray crosses one uniform cell. Its direct oxygen
        # source is attenuated at each subgroup's own extinction.
        view, xy = rh.CircularLobe(90.), [0., 1.5*R]
        image = rh.intensity(w, b, xy, view=view, transmission=True, subgroups=True)
        self.assertGreater(image["scattered"].sum(), 0.)
        g, p = w.grid(b), w.inputs.medium
        length = view.paths(g, xy)[0][0, 1]
        photons = p.molecular.split(w.phases(b)["cx_photons"][1, 0])
        tau = -np.log(image["transmission"][0])
        expected = length*photons/(4.*np.pi*g.volume[1])*(-np.expm1(-tau)/tau)
        assert_allclose(image["wind"][0], expected, rtol=2.e-12)
