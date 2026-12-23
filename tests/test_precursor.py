"""Control the spacing on either side of the forward shock."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.mesh import precursor_grid, precursor_scale, redistribute, shell_cells
from rincewind.physics import Cooling, Transport
from rincewind.radial import centers
from rincewind.wind import simulate


class Precursor(unittest.TestCase):
    def test_thermal_length(self):
        x = np.linspace(1., 2., 129)
        q = np.tile([1., -1., .1, 0.], (128, 1))
        q[:90] = [4., 1., 4., 0.]
        q[:80] = [20., 1., .5, 0.]
        q[90:94] = [1.2, -.8, .2, 0.]  # A small outer compression.
        j, length, w, ok = precursor_scale(x, q, q[:, 0] > 1.1, 80, .06, xp=np)
        self.assertTrue(ok)
        self.assertEqual(j, 90)
        self.assertAlmostEqual(w, 2.)
        self.assertAlmostEqual(length, .02)
        q[:, 1] = 0.
        self.assertFalse(precursor_scale(x, q, q[:, 0] > 1.1, 80, .06, xp=np)[-1])

    def test_widths_on_both_sides(self):
        n = 1024
        gap, band, _ = shell_cells(n)
        b, j = n//2+gap, n//2+gap+100
        x = 2.+np.arange(n+1)*1.e-5
        x[-1] = 100.
        h, length = 8.e-6, 8.e-5
        for target in (4, 8, 16, 32):
            for local in (1., 1.e-7):  # Also oversubscribe the cooling layer.
                y, fits, over = precursor_grid(x, centers(x), b, j, h, np.full(n, local), 32,
                                               length, target, x[b], xp=np)
                self.assertTrue(fits)
                if local < h:
                    self.assertTrue(over)
                self.assertEqual(len(y), n-b+1)
                self.assertAlmostEqual(y[0], x[b])
                self.assertAlmostEqual(y[-1], x[-1])
                self.assertTrue(np.all(np.diff(y) > 0.))
                self.assertAlmostEqual((y[1]-y[0])/h, 1., delta=.06)
                self.assertGreater(y[band-gap], x[j]+length)
                mask = (y[1:] > x[j]-length) & (y[:-1] < x[j]+length)
                self.assertGreaterEqual(mask.sum(), 2*target)
                np.testing.assert_allclose(np.diff(y)[mask], length/target, rtol=1.e-8)

    def test_reject_unsupported_meshes(self):
        for opts in (dict(precursor_cells=1), dict(precursor_cells=1, field_cells=4, spitzer=.01),
                     dict(precursor_cells=9), dict(precursor_cells=-1), dict(precursor_cells=1.5)):
            with self.assertRaisesRegex(ValueError, "precursor_cells"):
                simulate(n=256, diffusivity=.01, **opts)

    def test_compiled_motion_preserves_shell(self):
        n = 256
        x = jnp.linspace(.5, 3.5, n+1)
        k, gap = n//2, shell_cells(n)[0]
        q = np.tile([1., -1., .1, 0.], (n, 1))
        q[:k] = [1., 1., 4., 1.]
        q[k:k+gap] = [100., 1., 1., 0.]
        q[k+gap:k+gap+12] = [4., .5, 4., 0.]
        args = (x, 1., Cooling.power_law(1., 0., .01), Transport(diffusivity=.06), 1., 2, 16)

        def velocities(cells):
            motion = redistribute(*args, precursor_cells=cells)
            return jax.jit(lambda edges, state: motion(1., edges, state)[0])(x, jnp.asarray(q))

        plain, refined = map(velocities, (0, 8))
        np.testing.assert_allclose(plain[:k+gap+1], refined[:k+gap+1])
        self.assertGreater(np.max(abs(plain-refined)), 0.)
        self.assertEqual(refined[-1], 0.)
