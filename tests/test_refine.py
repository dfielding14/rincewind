"""Conservative higher-resolution branches of numbered bubble checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax.numpy as jnp
import numpy as np

from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.diagnostics import source_balance
from rincewind.radial import primitives
from rincewind.refine import Refinement, check_gas, refine, split_cells, subdivide
from rincewind.wind import initial_state


class Subdivision(unittest.TestCase):
    def test_cold_inflow(self):
        x = np.array([.1, .2, .200001, 1., 10.])
        gravity = (1., 10.)
        q = np.array([[1., -3., .001]])*np.arange(1., 5.)[:, None]
        state, _ = initial_state(x, q, gravity, 1., 0., 0., 0.)
        U = np.array(state.U)
        U[:, 3] = .25*U[:, 0]
        losses = np.arange(4.)
        for ratio in (2, 3, 8):
            finer = subdivide(x, ratio)
            child, rad = split_cells(finer, U, losses, gravity)
            np.testing.assert_array_equal(finer[::ratio], x)
            np.testing.assert_allclose(child.reshape(4, ratio, 4).sum(1), U, rtol=1e-13)
            np.testing.assert_allclose(rad.reshape(4, ratio).sum(1), losses, rtol=1e-13)
            gas = np.asarray(primitives(jnp.asarray(child), finer, gravity))
            np.testing.assert_allclose(gas[:, :2], np.repeat(q[:, :2], ratio, axis=0), rtol=1e-13)
            self.assertTrue(np.all(gas[:, 2] > 0))
            np.testing.assert_allclose(gas[:, 3], .25)
            self.assertLess(np.ptp(gas[:, 2].reshape(4, ratio), axis=1).max(), 1e-11)
        with self.assertRaisesRegex(ValueError, "Invalid gas"):
            check_gas(state._replace(U=state.U.at[0, 2].add(-1.)), gravity)


class RefinedRestart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.parent = cls.folder/"parent"/"00006.npz"
        cls.coarse = bubble(10., 30., 8., alpha=.5, n=32, end=.12, frames=6, diffusivity=.001, field_cells=1,
                            inflow_cells=1, cooling_cells=4, precursor_cells=1, moving_budgets=True,
                            parcel_edges=np.linspace(0., 1., 101), checkpoint=cls.parent.parent,
                            subcycle_enabled=False)
        cls.options = dict(n=64, end=.14, frames=2, checkpoint=cls.folder/"child")

    def test_continue_and_resume(self):
        old = self.coarse
        parent_bytes = self.parent.read_bytes()
        fine = refine(self.parent, **self.options)
        np.testing.assert_array_equal(fine["t"], [.12, .13, .14])
        self.assertEqual(fine["parent_n"], 32)
        np.testing.assert_array_equal(fine["edges"][0, ::2], old["edges"][-1])
        np.testing.assert_allclose(fine["U"][0].reshape(32, 2, 4).sum(1), old["U"][-1], rtol=1e-13)
        np.testing.assert_allclose(fine["shell_radiated"][0].reshape(32, 2).sum(1),
                                   old["shell_radiated"][-1], rtol=1e-13)
        for key in ("inflow_cells", "field_cells", "cooling_cells", "precursor_cells"):
            self.assertEqual(fine[key], 2*old[key])
        for key in ("steps", "outward", "force", "launch_flux", "inner_flux", "ambient_accreted", "parcel_e_rad"):
            np.testing.assert_array_equal(fine[key][0], old[key][-1], err_msg=key)
        np.testing.assert_array_equal(fine["moving_faces"][0], 2*old["moving_faces"][-1])
        np.testing.assert_array_equal(fine["parcel_edges"], old["parcel_edges"])
        self.assertGreater(len(old["crossing_time"]), 0)
        self.assertEqual(np.count_nonzero(fine["crossing_time"] <= .12), len(old["crossing_time"]))
        for key in ("crossing_time", "crossing_parcel", "crossing_direction"):
            np.testing.assert_array_equal(fine[key][:len(old[key])], old[key])
        shocked = np.isfinite(old["parcel_t_shock"])
        self.assertTrue(shocked.any())
        np.testing.assert_array_equal(fine["parcel_t_shock"][shocked], old["parcel_t_shock"][shocked])
        self.assertGreater(fine["steps"][-1], fine["steps"][0])
        np.testing.assert_allclose(fine["residual"], 0., atol=1e-9)
        np.testing.assert_allclose(source_balance(fine)[0], 0., atol=1e-11)
        self.assertLess(max(check_budgets(fine).values()), 1e-9)
        (self.options["checkpoint"]/"00002.npz").unlink()
        resumed = refine(self.parent, **self.options)
        for key in fine.keys()-{"seconds", "advance_seconds"}:
            np.testing.assert_array_equal(resumed[key], fine[key], err_msg=key)
        self.assertEqual(parent_bytes, self.parent.read_bytes())
        with self.assertRaisesRegex(ValueError, "different .*refined_from"):
            refine(self.parent.with_name("00001.npz"), **self.options)

    def test_reject_incompatible(self):
        for override, message in [({"n": 32}, "integer multiple"), ({"n": 60}, "integer multiple"),
                                  ({"checkpoint": self.parent.parent}, "separate"),
                                  ({"end": .12}, "later"), ({"energy": 1.}, "mesh targets")]:
            with self.assertRaisesRegex(ValueError, message):
                refine(self.parent, **{**self.options, **override})
        partial = self.parent.with_name("00007.npz")
        np.savez(partial, arr_0=.125, stop=.14)
        with self.assertRaisesRegex(ValueError, "completed output"):
            refine(partial, **self.options)

    def test_older_code_requires_opt_in(self):
        legacy = self.folder/"legacy"/self.parent.name
        legacy.parent.mkdir()
        legacy.write_bytes(self.parent.read_bytes())
        setup = self.parent.with_name("setup.txt").read_text()
        legacy.with_name("setup.txt").write_text(setup.replace('code = "', 'code = "older-'))
        with self.assertRaisesRegex(ValueError, "allow-code-change"):
            refine(legacy, **self.options)
        imported = Refinement(legacy, 64, allow_code_change=True)
        self.assertEqual(imported.t, .12)
        self.assertTrue(imported.origin["code"].startswith("older-"))

    def test_control(self):
        parent = self.folder/"control"
        old = bubble(10., 0., 8., n=16, end=.01, frames=1, checkpoint=parent)
        fine = refine(parent/"00001.npz", n=32, end=.02, frames=1, checkpoint=self.folder/"control2",
                      cooling_cells=6)
        self.assertTrue(fine["fixed"])
        self.assertEqual(fine["cooling_cells"], 6)
        np.testing.assert_array_equal(fine["edges"][-1, ::2], old["edges"][-1])
        np.testing.assert_allclose(fine["residual"], 0., atol=1e-9)
