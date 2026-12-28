"""Hydro substeps in a thin moving layer with accretion and a stellar pulse."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import AdvanceError, Medium, Reservoir, Wind
from rincewind.radiation.atoms import K_B, M_H
from test_radhydro_enrichment import network
from test_radhydro_wind import absorber


EDGES = np.array([1., 2., 3., 3.01, 3.02, 4., 5.])*1.e18
FLOW = [M_H, -5.e5, K_B*1.e4]


def wind(edges=EDGES, **changes):
    args = dict(material_face=2, material_cells=2, material_substeps=4,
                age=[0., 8.e9, 9.e10], mass=[0., 1.e19, 0.], power=[0., 1.e31, 0.],
                photons=[[0.], [2.e43], [0.]], comoving=True, injected=[0., 1.],
                reservoir=Reservoir(FLOW, FLOW, [0., 1.]), max_step=1.1e10,
                annuli=4, light_travel=True, field_tol=1.e-10)
    return Wind(edges, edges[1], absorber(), **(args | changes))


class MaterialSubsteps(unittest.TestCase):
    def first_trial(self, w, start):
        with self.assertRaises(AdvanceError) as caught:
            w.advance(start, 1.e11, limit=1)
        return caught.exception.state

    def test_pulse_and_accretion(self):
        w = wind()
        start = w.initial(1., 1.e4, FLOW[1], ions=[1., 0.])
        knot = self.first_trial(w, start)
        self.assertEqual(knot.time, 8.e9)
        self.assertEqual(knot.steps, 1)
        self.assertEqual(self.first_trial(w, knot).time, 8.e9+w.options.max_step)
        # With a linear ramp the source tracer grows quadratically. The
        # sink samples about 1/3 of its final fraction (1/2 for steady input).
        mean = knot.boundary[0, 3]/knot.boundary[0, 0]
        assert_allclose(mean, knot.U[0, 3]/knot.U[0, 0]/3., rtol=.14)
        end = w.advance(knot, 1.e11)
        ordinary = wind(material_substeps=1)
        ref = ordinary.advance(start, 1.e11)
        self.assertLess(2*end.steps, ref.steps)
        assert_allclose(end.ions/end.U[:, :1], ref.ions/ref.U[:, :1], atol=5.e-5)
        assert_allclose(end.U[:, :3], ref.U[:, :3], rtol=5.e-4)
        assert_array_equal(end.U[2:4, 0], start.U[2:4, 0])
        assert_allclose(end.ions.sum(axis=1), end.U[:, 0], rtol=1.e-12)
        self.assertLess(end.contact_radius, start.contact_radius)
        self.assertGreater(end.boost[1], 0.)
        assert_allclose([end.source[0], end.source[2]-end.boost[1], end.photons[0, 0]],
                        4.5e10*np.array([1.e19, 1.e31, 2.e43]), rtol=1.e-12)
        sink, supply = np.asarray(end.boundary)
        self.assertGreater(sink[0], 0.)
        assert_allclose(supply[0], 4*np.pi*EDGES[-1]**2*FLOW[0]*FLOW[1]*end.time)
        binding = w.inputs.plasma.binding[1]
        assert_allclose(supply[4], binding*supply[0], rtol=1.e-12)
        assert_allclose(end.out, sink+supply, rtol=1.e-12)
        # Each intercepted photon converts one neutral H atom to a proton.
        created = end.ions[:, 1].sum()+end.out[4]/binding-end.source[0]
        assert_allclose(created, M_H*end.photons[2, 0], rtol=1.e-8)
        r = w.residuals(end)
        mass, _, energy = start.initial[:3]
        assert_allclose([r["mass"]/mass, r["wind"]/end.source[0], r["energy"]/energy,
                         r["momentum"]/np.sqrt(mass*energy), r["photons"][0]/end.photons[0, 0]],
                        0., atol=5.e-12)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"layer.npz"
            w.save(knot, path)
            resumed = w.advance(w.resume(path), 1.e11)
            with self.assertRaises(ValueError):
                ordinary.resume(path)
        for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(resumed), strict=True):
            assert_array_equal(a, b)

    def test_only_layer_crossings_are_relaxed(self):
        sound = np.sqrt((5./3.)*FLOW[2]/FLOW[0])
        for face, factor in ((3, 4), (5, 1)):
            edges = EDGES.copy()
            edges[face] = edges[face-1]+5.e15
            w = wind(edges)
            s = self.first_trial(w, w.initial(1., 1.e4, ions=[1., 0.]))
            assert_allclose(s.time, factor*.4*5.e15/sound, rtol=1.e-12)
        w = wind(mass=1.e10, power=5.e25)
        s = self.first_trial(w, w.initial(1., 1.e4, ions=[1., 0.]))
        assert_allclose(s.time, .4*1.e18/1.e8, rtol=1.e-12)

    def test_rejected_macro_step_restores_every_inventory(self):
        # A bright flash exceeds the charge limit. Separately, a fast but
        # tenuous wind shortens the CFL time until 2N substeps cannot finish.
        flash = wind(photons=1.e47)
        for w in (flash, wind(photons=0., mass=1.e10, power=[0., 2.e28, 0.])):
            start = w.initial(1., 1.e4, FLOW[1], ions=[1., 0.])
            s = self.first_trial(w, start)
            self.assertEqual(s.rejected, 1)
            self.assertEqual(s.cap, 4.e9)
            self.assertEqual(s.sweeps > 0, w is flash)
            restored = s._replace(rejected=start.rejected, cap=start.cap, sweeps=start.sweeps)
            for a, b in zip(jax.tree.leaves(restored), jax.tree.leaves(start), strict=True):
                assert_array_equal(a, b)

    def test_enriched_outflow_without_reservoir(self):
        w = Wind(EDGES-EDGES[0], 1.e18, network(.01), mode="cie", enrichment={8: 3.},
                 material_face=2, material_cells=2, material_substeps=4, mass=1.e19, power=1.e31)
        s = w.advance(w.initial(1., 1.e6, 5.e5), 3.e10)
        self.assertIsNone(s.boundary)
        self.assertTrue(np.all(s.element_out[1] > 0.))
        assert_allclose(s.element_out.sum(), s.out[0], rtol=1.e-12)
        assert_allclose(w.residuals(s)["element_mass"]/s.initial[0], 0., atol=1.e-12)

    def test_requires_a_tracked_single_phase_layer_and_positive_integer(self):
        for value in (0, -1, 2.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "material"):
                wind(material_substeps=value)
        for opts in (dict(material_cells=0), dict(medium=Medium())):
            with self.assertRaisesRegex(ValueError, "material"):
                wind(**opts)
