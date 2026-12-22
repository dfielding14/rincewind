"""Stop a run, then continue and extend it. It must match an uninterrupted run bit for bit."""

import unittest
from tempfile import TemporaryDirectory

import numpy as np

from rincewind.bubble import bubble

RUN = dict(sonic=10., energy=30., speed=8., alpha=.5, n=96, end=.2, frames=10, diffusivity=1.e-3, field_cells=1.,
           cooling_cells=4., face_budgets=True, parcel_edges=np.linspace(0., 1., 101))


class Restart(unittest.TestCase):
    def test_continue_and_extend(self):
        def stop(t, steps, seconds):
            if t > .07:
                raise InterruptedError

        whole = bubble(**RUN)
        self.assertGreater(whole["substeps"][-1], 0)
        self.assertTrue(whole["crossing_time"][0] < .07 < whole["crossing_time"][-1])
        with TemporaryDirectory() as folder:
            with self.assertRaises(InterruptedError):
                bubble(**{**RUN, "end": .12, "frames": 6}, checkpoint=folder, progress=stop)
            run = bubble(**RUN, checkpoint=folder)
            for key in whole.keys() - {"seconds", "advance_seconds"}:
                np.testing.assert_array_equal(run[key], whole[key], err_msg=key)

            for change, message in ((dict(diffusivity=2.e-3), "different diffusivity"),
                                    (dict(frames=9), "output interval"), (dict(history="unused"), "history")):
                with self.assertRaisesRegex(ValueError, message):
                    bubble(**{**RUN, **change}, checkpoint=folder)
