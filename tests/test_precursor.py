"""Control the spacing on either side of the forward shock."""

from itertools import product
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.mesh import grid, precursor_grid, precursor_scale, redistribute, shell_cells
from rincewind.physics import Cooling, Transport
from rincewind.radial import centers
from rincewind.wind import simulate


class Precursor(unittest.TestCase):
    def test_inflow_focus_preserves_future_shell_faces(self):
        n = 512
        k, outer = n//2, n//2+shell_cells(n)[0]
        curve = Cooling.power_law(1., 0., .01)

        def profile(r):
            return 1., -1., curve.cutoff*r/4

        def launch(inflow, precursor):
            return grid(n, .05, 1., 100., profile, curve, inflow, False, False,
                        precursor_cells=precursor)

        base, _, _ = launch(0, 0)
        original, _, _ = launch(4, 0)
        x, rc, focus = launch(4, 8)
        self.assertGreater(original[outer], 2.*base[outer])
        np.testing.assert_array_equal(x[:outer+1], base[:outer+1])
        self.assertTrue(np.all(np.diff(x) > 0.))
        # Keep the smooth join and the inflow resolution at the cutoff.
        dx = np.diff(x)
        self.assertAlmostEqual(dx[outer]/dx[outer-1], 1., delta=.15)
        self.assertLess(dx[np.searchsorted(x, rc)-1], 1.1*np.diff(original)[np.searchsorted(original, rc)-1])
        apply = jax.jit(focus)
        np.testing.assert_allclose(apply(base, k), x)
        np.testing.assert_array_equal(apply(base, n), base)

    def test_inflow_focus_overlaps_future_shell(self):
        curve = Cooling.power_law(1., 0., .01)

        def profile(r):
            return 1., -1., curve.cutoff*r/2

        args = (512, .05, 1., 1000., profile, curve)
        base, _, _ = grid(*args, 0, False, False)
        original, _, ordinary = grid(*args, 16, False, False)
        x, rc, focus = grid(*args, 16, False, False, precursor_cells=8)
        k, outer = 256, 256+shell_cells(512)[0]
        self.assertGreater(base[outer], rc)
        self.assertLess(x[outer], rc)
        self.assertTrue(np.all(np.diff(x) > 0.))
        self.assertLess(np.diff(x)[np.searchsorted(x, rc)-1], 1.1*np.diff(original)[np.searchsorted(original, rc)-1])
        # Once the shell owns this interval, preserve its existing protection.
        np.testing.assert_allclose(focus(base, k+128), ordinary(base, k+128))

    def test_thermal_length(self):
        x = np.linspace(1., 2., 129)
        q = np.tile([1., -1., .1, 0.], (128, 1))
        # In the frame moving at +1, mass and momentum fluxes are 2 and 4.1.
        q[:90] = [4., .5, 3.1, 0.]
        q[:80] = [20., .9, 3.9, 0.]
        q[90:94] = [1.25, -.6, .9, 0.]  # Sample the inflow beyond this precursor.
        j, length, w, ok = precursor_scale(x, q, q[:, 0] > 1.1, 80, .06, xp=np)
        self.assertTrue(ok)
        self.assertEqual(j, 90)
        self.assertAlmostEqual(w, 2.)
        self.assertAlmostEqual(length, .02)
        q[:, 1] = 0.
        self.assertFalse(precursor_scale(x, q, q[:, 0] > 1.1, 80, .06, xp=np)[-1])

    def test_forward_shock_beyond_stronger_shell_compression(self):
        x = np.linspace(1., 2., 129)
        q = np.tile([1., -.5, .6, 0.], (128, 1))
        q[:80] = [200., 1.8, 2., 0.]
        q[80:82] = [100., 1.8, 3., 0.]
        q[82:88] = [1.5, -.7, .3, 0.]  # Largest velocity drop at face 82.
        q[88:100] = [3., 1.5, 6.6, 0.]  # Mach 3 shock moving at 2.5, ahead of the shell.
        q[112:] = [.8, -.55, .5, 0.]  # A weaker subsonic compression ahead.
        j, length, w, found = precursor_scale(x, q, q[:, 0] > 1.1*.8, 80, .001, xp=np)
        self.assertTrue(found)
        self.assertEqual(j, 100)
        self.assertAlmostEqual(w, 3.)  # Upstream sound speed is one.
        self.assertAlmostEqual(length, (2/3)*.001/3)

    def test_smooth_compression_has_no_shock(self):
        x = np.linspace(1., 2., 129)
        q = np.tile([1., -1., .6, 0.], (128, 1))
        q[:, :3] += (2.-centers(x))[:, None]*[1., .2, 1.]
        self.assertFalse(precursor_scale(x, q, q[:, 0] > 1.1, 80, .001, xp=np)[-1])

    def test_widths_on_both_sides(self):
        n = 1024
        gap, band, _ = shell_cells(n)
        tracker, j = n//2+gap, n//2+gap+100
        x = 2.+np.arange(n+1)*1.e-5
        x[-1] = 100.
        h, length = 8.e-6, 8.e-5
        # The tracking face can lead or trail the cold edge by several thermal lengths.
        targets = (1, 2, 3, 4, 8, 16, 32)
        for b, target, local in product((tracker-40, tracker, tracker+40), targets, (1., 1.e-7)):
            with self.subTest(b=b, target=target, local=local):
                y, fits, over = precursor_grid(x, centers(x), b, j, h, np.full(n, local), 32,
                                               length, target, x[tracker], xp=np)
                self.assertTrue(fits)
                if local < h:
                    self.assertTrue(over)
                self.assertEqual(len(y), n-tracker+1)
                self.assertEqual(y[0], x[tracker])
                self.assertEqual(y[-1], x[-1])
                self.assertTrue(np.all(np.diff(y) > 0.))
                self.assertAlmostEqual((y[1]-y[0])/h, 1., delta=.06)
                self.assertGreater(y[band-gap], x[j]+length)
                mask = (y[1:] > x[j]-length) & (y[:-1] < x[j]+length)
                self.assertGreaterEqual(mask.sum(), 2*target)
                np.testing.assert_allclose(np.diff(y)[mask], length/target, rtol=1.e-8)

    def test_band_must_clear_both_tracking_face_and_cold_edge(self):
        n = 256
        tracker = n//2+shell_cells(n)[0]
        x = np.linspace(1., 2., n+1)
        # Shock behind the tracker, or within one length of either inner boundary.
        for b, j in ((tracker-20, tracker-5), (tracker-20, tracker+2), (tracker+20, tracker+22)):
            with self.subTest(b=b, j=j):
                _, fits, _ = precursor_grid(x, centers(x), b, j, .001, np.ones(n), 16,
                                            .01, 8, x[tracker], xp=np)
                self.assertFalse(fits)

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
            return jax.jit(lambda edges, state: motion(1., edges, state)[0])

        default, precursor = map(velocities, (0, 8))
        plain, refined = default(x, q), precursor(x, q)
        np.testing.assert_allclose(plain[:k+gap+1], refined[:k+gap+1])
        self.assertGreater(np.max(abs(plain-refined)), 0.)
        self.assertEqual(refined[-1], 0.)

        # A thinner shell leaves the shock behind the tracking face.
        q[k+gap-20:-20] = q[k+gap:]
        np.testing.assert_allclose(precursor(x, q), default(x, q))

    def test_cold_exterior_keeps_inner_edge(self):
        n = 256
        k = n//2
        a, b = k-3, k+shell_cells(n)[0]
        curve = Cooling.power_law(1., 0., .01)
        x0, _, _ = grid(n, .5, 1., 3.5, None, curve, 0, False, False)
        x = jnp.concatenate((x0[:n//32], jnp.linspace(1., 3.5, n-n//32+1)))
        motion = redistribute(x0, 1., curve, Transport(diffusivity=.003), 1., 4, 16, precursor_cells=4)

        @jax.jit
        def move(x, q):
            w, horizon, advance = motion(1., x, q)
            return w, advance(horizon)

        for v in (-.3, .3):
            # The tracer is ahead of k but the thermal edge lies behind it.
            q = np.tile([1., -1., .1, 0.], (n, 1))
            q[:a] = [1., v, 1., 1.]
            q[a:b] = [100., v, 1., 0.]
            q[a:k+6, 3] = 1.
            reference, _ = move(x, q)  # Shell ends at the shock.
            self.assertLess(reference[k], v)
            for separate in (False, True):
                # No outer temperature rise, even with a shock farther out.
                q[b, 2] = .01
                if separate:
                    q[b+1:b+12] = [4., .5, 4., 0.]
                w, updated = move(x, q)
                np.testing.assert_allclose(w[:b+1], reference[:b+1])
                self.assertTrue(np.all(np.diff(updated) > 0.))
                self.assertEqual(updated[-1], x[-1])
                np.testing.assert_array_equal(updated[:n//32+1], x[:n//32+1])

            # A contracting shell cannot push the tracker inside the launch buffer.
            if v < 0:
                _, pinned = move(x0, q)
                self.assertEqual(pinned[k], x0[k])
                self.assertTrue(np.all(np.diff(pinned) > 0.))

            # Without an inner temperature drop we still follow the tracer.
            q[a-1, 2] = .01
            self.assertGreater(move(x, q)[0][k], v)

    def test_shock_moves_independently_of_expanding_shell(self):
        n, cells, width = 256, 4, 1.e-5
        gap, band, _ = shell_cells(n)
        k, b = n//2, n//2+gap
        x = 1.+(jnp.arange(n+1)-8)*width
        x = x.at[-1].set(100.)
        # Fill the cooling budget and leave nine fine cells behind the
        # shock (one length, a cell for interpolation, one length for lag).
        target = b+(band-gap)//2+9
        incoming = 1.6
        transport = Transport(diffusivity=1.5*incoming*cells*width)
        curve = Cooling.power_law(1.e4, 0., .01)
        motion = redistribute(x, 1., curve, transport, 1., 4, 16, precursor_cells=cells)

        @jax.jit
        def move(x, q):
            w, horizon, advance = motion(1., x, q)
            return w, advance(horizon)

        # A Mach 3 jump displaced from its intended position.
        # For the retreating jump the gas crosses the mesh faster
        # than it enters the shock. For the expanding jump it is slower.
        p = (incoming/3)**2/(5/3)
        for speed, offset in ((-1., -2), (1.2, 3)):
            front = target+offset
            q = np.tile([1., speed-incoming, p, 0.], (n, 1))
            q[:k] = [1., .3, 1., 1.]
            q[k:b] = [100., .3, 1., 0.]
            q[b:front] = [3., speed-incoming/3, 11*p, 0.]
            w, updated = move(x, q)
            base = w[b]*(x[-1]-x[front])/(x[-1]-x[b])
            crossing = max(incoming, abs(q[front+2, 1]-float(base)))
            self.assertAlmostEqual(float(w[front]-base), offset*crossing/cells)
            self.assertGreater((w[front]-speed)*offset, 0.)
            self.assertTrue(np.all(np.diff(updated) > 0.))
            self.assertEqual(updated[-1], x[-1])
