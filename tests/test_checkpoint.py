"""Kill a run, then continue and extend it in a new process. It must match an uninterrupted run bit for bit."""

import os
import shutil
import signal
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

import numpy as np

from rincewind.checkpoint import claim, lock, save
from rincewind.wind import simulate

WIND = "10 30 8 --alpha .5 --n 96 --diffusivity 1e-3 --field-cells 1 --cooling-cells 4 --parcels 100 1".split()
# Unrounded, the output times these two runs share would differ in their last digits.
SHORT, LONG = "--end .28 --frames 20".split(), "--end .35 --frames 25".split()


def start(out, length, *checkpoint):
    """Run the wind command as a job of its own. Several jobs may share one GPU."""
    return subprocess.Popen(
        [sys.executable, "-m", "rincewind.bubble", *WIND, *length, "--out", out, *checkpoint],
        cwd=Path(__file__).parents[1], env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def finish(job):
    """Wait for a job and return its exit code and messages."""
    messages = job.communicate()[1]
    return job.returncode, messages


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.folder = Path(temporary.name)
        cls.saved = cls.folder/"saved"
        whole = start(cls.folder/"whole.npz", LONG)
        short = start(cls.folder/"short.npz", SHORT, "--checkpoint", cls.saved, "--checkpoint-minutes", "0")
        while short.poll() is None and not (cls.saved/"00005.npz").exists():
            sleep(.01)
        short.kill()
        cls.killed, cls.outputs = finish(short), len(list(cls.saved.glob("0*.npz")))
        cls.completed = finish(start(cls.folder/"continued.npz", LONG, "--checkpoint", cls.saved)), finish(whole)

    def assert_same(self, run, whole):
        self.assertEqual(set(run), set(whole))
        for key in set(whole) - {"seconds", "advance_seconds"}:
            np.testing.assert_array_equal(run[key], whole[key], err_msg=key)

    def test_kill_continue_and_extend(self):
        self.assertEqual(self.killed[0], -signal.SIGKILL, self.killed[1])
        self.assertLess(self.outputs, 21)
        for code, messages in self.completed:
            self.assertEqual(code, 0, messages)
        with np.load(self.folder/"whole.npz") as whole, np.load(self.folder/"continued.npz") as run:
            self.assert_same(run, whole)
            stop = whole["t"][self.outputs]
            self.assertTrue(whole["crossing_time"][0] < stop < whole["crossing_time"][-1])
            self.assertGreater(whole["substeps"][-1], 0)

    def test_timer(self):
        """Stop between outputs, some steps after a parcel event. The next run must start from there."""
        options = dict(n=32, end=.05, frames=2, subcycle_enabled=False, parcel_edges=np.linspace(0., .05, 21))
        with self.assertRaisesRegex(ValueError, "needs a checkpoint folder"):
            simulate(**options, checkpoint_minutes=15.)

        def save_and_stop(folder, i, stop, state, seconds, crossings):
            between = len(crossings) > 0 and crossings[-1][0, 0] < state.t < stop
            save(folder, i, stop, state, seconds+1.e6*between, crossings)
            if between:
                raise KeyboardInterrupt

        whole = simulate(**options)
        options["checkpoint"] = self.folder/"timed"
        options["checkpoint"].mkdir()
        with patch.multiple("rincewind.wind", BATCH=100, save=save_and_stop), self.assertRaises(KeyboardInterrupt):
            simulate(**options, checkpoint_minutes=0.)
        continued = simulate(**options)
        self.assertGreater(continued["seconds"], 1.e6)  # Only the save between outputs has this clock reading.
        self.assert_same(continued, whole)
        self.assert_same(simulate(**options), whole)

    def test_other_runs_are_refused(self):
        with self.assertRaisesRegex(ValueError, "different .*sonic"):
            claim(self.saved, sonic=1.)
        with self.assertRaisesRegex(ValueError, "history"):
            claim(self.saved, history="unused")
        orphan = shutil.copytree(self.saved, self.folder/"orphan")
        (orphan/"setup.txt").unlink()
        with self.assertRaisesRegex(ValueError, "no setup.txt"):
            claim(orphan, sonic=1.)

    def test_unsafe_outputs(self):
        gap, damaged = (shutil.copytree(self.saved, self.folder/name) for name in ("gap", "damaged"))
        (gap/"00010.npz").unlink()
        os.truncate(damaged/"00025.npz", 1000)
        writing = lock(self.saved)
        jobs = {"Delete every later output": start(self.folder/"a.npz", LONG, "--checkpoint", gap),
                "Keep the original output interval": start(self.folder/"b.npz", SHORT[:3]+["19"], "--checkpoint", self.saved),
                "Another job is writing": start(self.folder/"c.npz", "--end .42 --frames 30".split(), "--checkpoint", self.saved)}
        repaired = start(self.folder/"repaired.npz", LONG, "--checkpoint", damaged)
        # Anyone may read the outputs so far while another job is writing.
        look = start(self.folder/"look.npz", "--end .14 --frames 10".split(), "--checkpoint", self.saved)
        for message, job in jobs.items():
            self.assertIn(message, finish(job)[1])
        self.assertFalse((gap/"00010.npz").exists())
        for job in (repaired, look):
            code, messages = finish(job)
            self.assertEqual(code, 0, messages)
        with np.load(self.folder/"whole.npz") as whole, np.load(self.folder/"repaired.npz") as run:
            self.assert_same(run, whole)
        writing.close()
