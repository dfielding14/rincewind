"""Cold enthalpy and cumulative transfers across a change of mesh."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.clouds import Clouds
from rincewind.diagnostics import source_balance
from rincewind.geometry import Fluted
from rincewind.population import BreakupCoagulation
from rincewind.radial import centers, volumes
from rincewind.refine import refine, split_clouds, subdivide


class CloudRefinement(unittest.TestCase):
    def test_split_streams(self):
        x = np.array([.05, .1, .10000000001, 1., 6., 10.])
        edges = subdivide(x, 3)
        tube = Fluted(1., .12, 2., .1)
        mass = np.arange(1., 6.)
        for vc in (0., 1.):
            def energy(r, v):
                return .02 + .5*v**2 + vc**2*(np.log(r/10.)-1.)

            C = np.array([np.column_stack((mass, mass*v, mass*energy(centers(x, tube), v),
                                           mass*.35, mass/m)) for v, m in ((-2., .3), (3., .8))])
            children, loss = split_clouds(edges, C, mass, (vc, 10.), tube)
            np.testing.assert_allclose(children.reshape(2, 5, 3, 5).sum(axis=2), C, rtol=2.e-14)
            np.testing.assert_allclose(loss.reshape(5, 3).sum(axis=1), mass, rtol=2.e-14)
            for group, v, m in zip(children, (-2., 3.), (.3, .8)):
                M, P, E, W, N = group.T
                self.assertTrue(np.all(M > 0.))
                np.testing.assert_allclose(E/M, energy(centers(edges, tube), v), atol=2.e-14)
                np.testing.assert_allclose(P/M, v)
                np.testing.assert_allclose(W/M, .35)
                np.testing.assert_allclose(M/N, m)
                if vc == 0.:
                    np.testing.assert_allclose(M/volumes(edges, tube), np.repeat(mass/volumes(x, tube), 3))

    def test_restart_with_active_exchange(self):
        clouds = Clouds(.001, .3, 1.e-5, .01, launch_inner=.8,
                        population=BreakupCoagulation(fragment_efficiency=.01))
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)/"parent"
            old = bubble(.1, 50., 5., n=16, end=.6, frames=3, clouds=clouds,
                         checkpoint=parent, moving_budgets=True)
            options = dict(n=32, end=.65, frames=2, checkpoint=Path(tmp)/"fine")
            fine = refine(parent/"00003.npz", **options)
            resumed = refine(parent/"00003.npz", **options)
        self.assertEqual(Clouds.from_run(fine), clouds)
        for key in ("U", "cold_U", "shell_radiated", "mix_shell_radiated"):
            parts = fine[key][0].reshape(16, 2, *old[key].shape[2:])
            np.testing.assert_allclose(parts.sum(axis=1), old[key][-1], rtol=2.e-13)
            np.testing.assert_array_equal(resumed[key], fine[key])
        np.testing.assert_array_equal(fine["moving_faces"][0], 2*old["moving_faces"][-1])
        for key in ("cold_injected", "cold_gravity_error", "cloud_fragmented",
                    "hot_exchange", "launch_hot_exchange", "moving_hot_exchange"):
            self.assertTrue(np.any(old[key][-1] != 0.), key)
            np.testing.assert_array_equal(fine[key][0], old[key][-1])
        self.assertGreater(fine["mix_radiated"][-1], fine["mix_radiated"][0])
        for key in ("residual", "hot_residual", "cold_residual"):
            np.testing.assert_allclose(fine[key], 0., atol=1.e-9)
        np.testing.assert_allclose(source_balance(fine)[0], 0., atol=1.e-11)
        self.assertLess(max(check_budgets(fine).values()), 1.e-10)
