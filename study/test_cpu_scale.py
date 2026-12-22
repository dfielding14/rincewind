"""Test CPU scaling arithmetic and eligibility without JAX or Slurm."""
import json
import unittest

from .cpu_scale import aggregate, cpu_groups, layouts, report
from .gpu_scale import N, cpu_reference, ms_per_step


def trial(start=0., duration=1., used=1., steps=20):
    samples = [dict(start=start+i*duration, finish=start+(i+1)*duration,
                    cpu_s=duration*used, advance_s=.9*duration, steps=steps)
               for i in range(3)]
    return dict(samples=samples, energy=1., mass=2., radiated=3.)


def layout(*trials, cores=1):
    return dict(n=4096, cores=cores, workers=len(trials),
                records=[dict(launch=t, patch=t) for t in trials])


class CPUScaling(unittest.TestCase):
    def test_cpu_and_gpu_use_the_same_patch_median(self):
        row = layout(trial())
        row["records"][0]["patch"]["samples"][2]["advance_s"] = 12.
        self.assertAlmostEqual(aggregate(row["records"], "patch")["ms_step"], 45.)
        self.assertAlmostEqual(ms_per_step(row["records"][0]["patch"], "patch"), 45.)

    def test_gpu_requires_a_usable_cpu_reference(self):
        good = dict(layout(trial()), n=N)
        bad = dict(layout(trial()), n=N)
        del bad["records"][0]["patch"]
        incomplete = [json.dumps(layout(trial())), json.dumps(bad),
                      json.dumps(dict(n=N, workers=1, error="failed"))]
        with self.assertRaisesRegex(ValueError, "CPU launch and patch"):
            cpu_reference(incomplete)
        self.assertEqual(cpu_reference(incomplete + [json.dumps(good)]), {1: good["records"][0]})

    def test_noncontiguous_affinity(self):
        self.assertEqual(cpu_groups({7, 1, 11, 20}, 2, 2), [[1, 7], [11, 20]])
        with self.assertRaises(ValueError):
            cpu_groups({1, 3}, 2, 2)
        for _, cores, workers in layouts():
            self.assertTrue(workers == 1 or workers*cores == 16)
            self.assertLessEqual(cores*workers, 16)

    def test_wall_time_includes_slowest_worker_and_start_offset(self):
        group = layout(trial(), trial(.1, 2., 1.5))["records"]
        x = aggregate(group, "launch")
        self.assertAlmostEqual(x["windows_s"], 2/6.1)
        self.assertAlmostEqual(x["cores_used"], (3+9)/(3+6))
        self.assertAlmostEqual(x["ms_step"], 1000*(2.7+5.4)/120)
        self.assertAlmostEqual(aggregate(group, "patch")["windows_s"], 2/3.1)

    def test_never_credit_different_work(self):
        base = layout(trial())
        happy = layout(trial(duration=.5, used=1.8), cores=2)
        diff = layout(trial(), trial(steps=21))
        fail = layout(trial(), dict(trial(), energy=5.))
        a, b, c, d = [x for x in report([base, happy, diff, fail]) if x["kind"] == "launch"]
        self.assertEqual(a["speedup"], 1.)
        self.assertEqual(b["speedup"], 2.)
        self.assertEqual(b["throughput_ratio"], 2.)
        self.assertIsNone(c["throughput_ratio"])
        self.assertIsNone(d["speedup"])
        self.assertTrue(all(not x["matched"] for x in report([happy])))

    def test_failed_layout_preserves_other_windows(self):
        missing = dict(n=4096, cores=2, workers=1, error="failed")
        partial = layout(trial(), cores=4)
        del partial["records"][0]["patch"]
        rows = list(report([layout(trial()), missing, partial]))
        self.assertEqual([r["kind"] for r in rows], ["launch", "patch", "launch"])


if __name__ == "__main__":
    unittest.main()
