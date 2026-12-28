"""Conservation across the hot gas, cloud skins and a radiating open lobe."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail, MixingParcel
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.radiation.atoms import EV


def lobe(molecular=False):
    """Synthetic H/C/O/Mg/Si/Fe gas with oxygen lines or molecular clouds."""
    net = plasma(EV*np.array([12.4, 20., 100., 800.])) if molecular else plasma()
    if molecular:
        net.binding[1] = net.weight[1]*13.6*EV
    net = net._replace(impact=net.impact.copy(), alpha=net.alpha.copy())
    net.impact[:, 0] = 1.e-12
    net.alpha[:, 1] = 1.e-12
    net.sigma[0, 1] = 1.e-18
    net.power[:] = 1.e-22
    net.bands[..., 0] = .2*net.power/net.photon[0]
    neutral = (net.electrons == 0.).astype(float)
    bare = np.r_[np.diff(net.element) != 0, True].astype(float)

    R = 1.e19
    law = MixingParcel(cooling_path=True, deterministic=True, residence=12.)
    clouds = Clouds(0., 0., 1.e31, 1.e12, law=law)
    eddies = Cascade(.3, R/4., mixing=.2, separate_wakes=True, flux_memory=True)
    lines = rh.InterfaceCX(speed=[5.e7], sigma=[[1.e-15]*3], column=2.e15,
                           photons=[np.eye(3)], energy=[20., 40., 60.],
                           cascade=[[30., 50., 70.]])
    medium = rh.Medium(
        clouds=clouds, layers=2, exchange_depth=.2, cloud_ions=neutral,
        internal=rh.CloudTurbulence(1.e5, capture=.5), slip_heat=.8,
        turbulence=eddies, wake=Wake(), stress=rh.WakeStress(.8, 1.),
        cascade_delay=True, dust=dust.mixture(net, sizes=2, mixing=True),
        capture_dust=True, ambient_dust=.2, implicit=True,
        interface_light="path", interface_cx=lines)
    if molecular:
        tail = CloudTail(bow_shock=True, postshock=True, cooling_fraction=.98,
                         ratios=rh.MixingRatios.lognormal(.7, 2))
        medium = replace(medium, interface_cx=None, molecular=rh.Molecular(fraction=.4),
                         clouds=replace(clouds, law=tail, f_cool=1., f_mix=1.),
                         grain_collisions=dust.Collisions(), slip_heat=1.,
                         cloud_advection="linear", capture_eddy_heat=1.,
                         turbulence=replace(eddies, flux_memory=False, ejecta_drag=1.),
                         entropy_mixing="separate")
    boundary = np.array([2.e-24, -4.e7, 1.e-9])
    wind = rh.Wind(np.linspace(.2*R, 2.*R, 5), R, net, medium=medium,
                   reservoir=rh.Reservoir(boundary, boundary, bare),
                   geometry=Flared(R, 4.*R, omega=np.pi), tube=4,
                   injected=bare, mass=1.e22, power=1.e38, enrichment={8: 2.},
                   photons=[0., 1.e45, 0., 0.])
    state = wind.initial(1., 3.e6, -3.e7, ions=bare, eddies=(2.e6, R/2.),
                         clouds=rh.CloudSeed(1.e-24, 2.e7, 1.e4))
    return wind, state


class CoupledLobe(unittest.TestCase):
    def test_molecular_skins_with_entropy_transport(self):
        w, start = lobe(molecular=True)
        end = w.advance(w.advance(start, 1.e6), 2.e6)
        b = w.transfers(end)
        for key in ("growth", "shedding", "dust_capture_eroded", "dust_ejected",
                    "h2_lw", "h2_formed", "ejecta_drag"):
            self.assertGreater(np.sum(b[key]), 0., key)
        self.assertGreater(abs(b["entropy_work"]), 0.)
        r = self.check_budgets(w, start, end)
        assert_allclose(r["h2"]/b["h2_initial"].sum(), 0., atol=2.e-13)

    def test_capture_and_return_share_the_oxygen_budget(self):
        w, start = lobe()
        mid = w.advance(start, 1.e9)
        with TemporaryDirectory() as d:
            path = Path(d)/"lobe.npz"
            w.save(mid, path)
            restored = w.resume(path)
        end = w.advance(mid, 2.e9)
        replay = w.advance(restored, 2.e9)
        for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(replay), strict=True):
            assert_array_equal(a, b)

        b = w.transfers(end)
        for k in ("growth", "cx_captures", "dust_absorbed", "dust_eroded",
                  "stellar_K", "wake", "internal_capture", "dissipated"):
            self.assertGreater(np.sum(b[k]), 0., k)
        self.assertGreater(end.light_boundary[2].sum(), 0.)

        self.check_budgets(w, start, end)

    def check_budgets(self, w, start, end):
        r = w.residuals(end)
        for key in ("energy", "turbulent_energy", "internal_energy"):
            assert_allclose(r[key]/start.initial[2], 0., atol=2.e-12)
        for key in ("mass", "element_mass", "dust_mass"):
            assert_allclose(r[key]/start.initial[0], 0., atol=2.e-13)
        assert_allclose(r["momentum"]/start.initial[1], 0., atol=2.e-12)
        assert_allclose(r["photons"]/(1.+end.photons.sum(0)), 0., atol=2.e-12)
        return r
