"""Check supply, accretion and wind escape through finite spherical boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.clouds import Clouds
from rincewind.radhydro import Displacement, Medium, Reservoir, Wind, gas, hydrogen, plasma
from rincewind.radiation.atoms import K_B, M_H


EDGES = np.arange(1., 6.)*1.e18
NEUTRAL = np.array([1., 0., 1., 0., 0.])
BARE = np.array([0., 1., 0., 0., 1.])


def frozen():
    """Inert H and He retain their charge and stored ionization energy."""
    rates = dict(Z=[1, 2], abundance=[1., .1], atomic_weight=[1., 4.],
                 threshold=[13.6, 0., 24.6, 54.4, 0.], logT=[2., 8.], energy=[60.],
                 sigma=np.zeros((5, 1)), impact=np.zeros((2, 5)), recombination=np.zeros((2, 5)))
    return plasma(rates, np.zeros((2, 5, 2)))


class ReservoirFlow(unittest.TestCase):
    def test_closed_sink_pressure_follows_rarefaction(self):
        rho, p = 1.4*M_H, 1.1*K_B*1.e4
        flow = [rho, -3.e5, p]
        w = Wind(EDGES, EDGES[1], frozen(), reservoir=Reservoir(flow, flow, NEUTRAL))
        g = w.inputs.grid
        for mach, scale in [(.3, 1.), (.3, 1.+1.e-13), (3.5, 1.)]:
            v = mach*np.sqrt((5./3.)*scale*p/rho)
            s = w.initial(1., scale*1.e4, v, ions=NEUTRAL)
            F, _ = gas.fluxes(g, s.U, w.inputs.reservoir)
            pressure = scale*p*max(1.-mach/3., 0.)**5
            assert_allclose(F[0]/g.area[0], [0., pressure, 0., 0.], rtol=1.e-13)

    def test_supersonic_sink_carries_full_mass_flux(self):
        edges = np.geomspace(1.e18, 3.e18, 9)

        def profile(r):
            x = r/edges[0]
            rho = M_H*x**-1.5
            return np.column_stack((rho, -1.e7*x**-.5, rho*1.e12))

        for flag in (False, True):
            w = Wind(edges, edges[2], hydrogen(), reservoir=profile, pressure_sink=flag)
            s = w.initial_flow(profile)
            F, _ = gas.fluxes(w.inputs.grid, s.U, w.inputs.reservoir)
            assert_allclose(F[0, 0], -4*np.pi*edges[0]**2*M_H*1.e7, rtol=2.e-13)

    def test_pressure_sink_drains_expanding_gas_and_its_ions(self):
        net = frozen()
        flow = [1.4*M_H, -6.e5, K_B*1.e4]
        options = dict(reservoir=Reservoir(flow, flow, NEUTRAL), material_face=2,
                       potential=lambda r: np.full_like(r, -2.5e12))
        w = Wind(EDGES, EDGES[1], net, pressure_sink=True, **options)
        start = w.initial(1., 5.e4, [1.e5, 0., -1.e5, -5.e5], ions=BARE)
        s = w.advance(start, 1.e10)
        sink, outer = np.asarray(s.boundary)
        self.assertGreater(sink[0], 0.)
        self.assertLess(outer[0], 0.)
        lost = np.array([sink[0]*BARE, outer[0]*NEUTRAL])
        assert_allclose(s.boundary[:, 4], lost @ net.binding)
        assert_allclose(s.ions.sum(0), start.ions.sum(0)-lost.sum(0), rtol=1.e-12)
        assert_allclose(s.U.sum(0), s.initial[:4]+s.source[:4]-s.out[:4], rtol=1.e-12)
        default = Wind(EDGES, EDGES[1], net, **options)
        ordinary = Wind(EDGES, EDGES[1], net, pressure_sink=False, **options)
        self.assertEqual(default._signature, ordinary._signature)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"draining.npz"
            w.save(s, path)
            assert_array_equal(w.resume(path).boundary, s.boundary)
            with self.assertRaises(ValueError):
                default.resume(path)
        with self.assertRaisesRegex(ValueError, "reservoir"):
            Wind(EDGES, EDGES[1], net, pressure_sink=True)
        with self.assertRaisesRegex(ValueError, "pressure_sink"):
            Wind(EDGES, EDGES[1], net, pressure_sink="yes", **options)
        clouds = Clouds(0., 2.e6, 1.e29, 7.e11)
        with self.assertRaisesRegex(ValueError, "dilute"):
            Wind(EDGES, EDGES[1], net, pressure_sink=True, **options,
                 medium=Medium(clouds=clouds, displacement=Displacement(1.e25)))

    def test_cie_at_profile_pressure_even_with_incident_light(self):
        net = hydrogen([14., 17.])

        def profile(r):
            n = (EDGES[-1]/r)**2
            return np.stack((M_H*n, np.full_like(n, -3.e5), n*K_B*(1.e4+r/1.e14)), axis=-1)

        w = Wind(EDGES, EDGES[1], net, reservoir=profile, background=1.e10)
        q = w.profile(w.initial_flow(profile))
        assert_allclose(np.column_stack((q["density"], q["velocity"], q["pressure"])),
                        profile(q["radius"]), rtol=1.e-12)
        b = w.inputs.reservoir
        assert_allclose([b.inner, b.outer], profile(EDGES[[0, -1]]))
        x = np.r_[q["fractions"][:, 1], b.ions[1]]
        T = (1.e4+np.r_[q["radius"], EDGES[-1]]/1.e14)/(1.+x)
        ion = np.interp(np.log10(T), net.logT, net.impact[:, 0])
        rec = np.interp(np.log10(T), net.logT, net.alpha[:, 1])
        assert_allclose(x, ion/(ion+rec), rtol=2.e-7)

    def test_moving_inflow_carries_distinct_ions_at_each_boundary(self):
        net = frozen()
        ambient = np.array([1., 0., 0., 1., 0.])
        flow = [1.4*M_H, -6.e5, K_B*1.e4]
        w = Wind(EDGES, EDGES[1], net, reservoir=Reservoir(flow, flow, BARE),
                 material_face=2, potential=lambda r: np.full_like(r, -2.5e12))
        start = w.initial(1., 1.e4, [-3.e6, -1.2e6, -7.e5, -5.e5], ions=ambient)
        s = w.advance(start, 5.e10)
        self.assertLess(s.contact_radius, start.contact_radius)
        sink, outer = np.asarray(s.boundary)
        self.assertGreater(sink[0], 0.)
        self.assertLess(sink[1], 0.)
        self.assertGreater(outer[1], 0.)
        self.assertGreater(outer[2], 0.)  # Imported gas has negative Bernoulli parameter.
        assert_allclose(outer[0], 4*np.pi*EDGES[-1]**2*flow[0]*flow[1]*s.time)
        lost = np.array([sink[0]*ambient, outer[0]*BARE])
        assert_allclose(s.boundary[:, 4], lost @ net.binding)
        assert_allclose(s.ions.sum(0), start.ions.sum(0)-lost.sum(0), rtol=1.e-12)
        assert_allclose(w.profile(s)["fractions"] @ net.members, 1., rtol=1.e-12)
        assert_allclose(s.out, sink+outer, rtol=1.e-12)
        assert_allclose(s.U.sum(0), s.initial[:4]+s.source[:4]-s.out[:4], rtol=1.e-12)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"inflow.npz"
            w.save(s, path)
            assert_array_equal(w.resume(path).boundary, s.boundary)

    def test_wind_closes_sink_and_reverses_outer_flux(self):
        net = frozen()
        flow = [1.4*M_H, -3.e5, 1.1*K_B*1.e4]
        w = Wind(EDGES, EDGES[1], net, reservoir=Reservoir(flow, flow, NEUTRAL),
                 mass=1.e20, power=1.e35, injected=BARE)
        start = w.initial(1., 1.e4, flow[1], ions=NEUTRAL)
        early = w.advance(start, 1.e11)
        self.assertGreater(early.boundary[0, 0], 0.)
        self.assertLess(early.boundary[1, 0], 0.)
        end = w.advance(early, 1.e12)
        assert_allclose(end.boundary[0, 0], early.boundary[0, 0], rtol=1.e-12)
        self.assertGreater(end.boundary[1, 0], 0.)
        self.assertGreater(end.boundary[1, 3], 0.)
        # Only injected gas carries binding energy. It must follow the wind tracer.
        assert_allclose(end.boundary[:, 4], end.boundary[:, 3]*(BARE @ net.binding), rtol=1.e-12)
        assert_allclose(end.U.sum(0), end.initial[:4]+end.source[:4]-end.out[:4], rtol=1.e-12)

    def test_supply_fractions_must_sum_to_one_per_element(self):
        flow = [1.4*M_H, -3.e5, K_B*1.e4]
        with self.assertRaises(ValueError):
            Wind(EDGES, EDGES[1], frozen(), reservoir=Reservoir(flow, flow, [.9, 0., .6, .5, 0.]))
