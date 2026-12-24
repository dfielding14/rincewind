"""Exercise checkpoint reuse and group scheduling without evolving a wind."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from rincewind.checkpoint import claim
from study import adaptive


def family():
    return {f'wind{i}': (f'control{i}', dict(sonic=10., energy=30., speed=2., n=64,
             diffusivity=d, parcel_edges=np.linspace(0., 4., 9), field_cells=2, precursor_cells=2))
            for i, d in enumerate((1.e-4, 1.e-3))}


def review(wind, control):
    np.testing.assert_array_equal(wind['t'], control['t'])
    return dict(end=float(wind['t'][-1]), n=int(wind['n']), model=dict(speed=float(wind['speed']), rout=100.),
                cadence=.0125, events=[], guards=[], confined=False, diffusivity=float(wind['diffusivity']))


class Adaptive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = []

    def simulate(self, *, checkpoint, end, frames, **kwargs):
        claim(checkpoint, **kwargs)
        self.calls.append((checkpoint.name, end))
        self.assertEqual(frames, int(80*end))
        if not kwargs['energy']:
            self.assertEqual(kwargs['field_cells'], 0)
            self.assertEqual(kwargs['precursor_cells'], 0)
        return dict(t=np.linspace(0., end, frames+1), diffusivity=kwargs['diffusivity'],
                    n=kwargs['n'], speed=kwargs['speed'])

    def test_resume(self):
        def interrupt(tasks_fn, tasks):
            for task in tasks:
                if len(self.calls) == 5:
                    raise KeyboardInterrupt
                yield tasks_fn(task)

        with patch.multiple(adaptive, bubble=self.simulate, assess=review, check=lambda run: None):
            with self.assertRaises(KeyboardInterrupt):
                adaptive.run_family(self.root, family(), map_cases=interrupt)
            self.assertFalse((self.root/'t6.25/wind0.decision.json').exists())
            result = adaptive.run_family(self.root, family())
            self.assertEqual((result['action'], result['end']), ('stop', 12.5))
            self.assertEqual(len(self.calls), 12)
            self.assertEqual(len(set(self.calls)), 12)
            first = json.loads((self.root/'t3/wind0.decision.json').read_text())
            self.assertEqual(first['next_end'], 6.25)
            self.assertEqual(adaptive.run_family(self.root, family()), result)
            self.assertEqual(len(self.calls), 12)
            cases = family()
            for _, opts in cases.values():
                opts['energy'] = 3.
            with self.assertRaisesRegex(ValueError, 'energy'):
                adaptive.run_family(self.root, cases)

    def test_hold(self):
        def guarded(wind, control):
            r = review(wind, control)
            if r['diffusivity'] == .001:
                r['guards'].append('outer boundary margin')
            return r

        with patch.multiple(adaptive, bubble=self.simulate, assess=guarded, check=lambda run: None):
            self.assertEqual(adaptive.run_family(self.root, family())['action'], 'hold')
            self.assertEqual(len(self.calls), 4)
            self.assertFalse((self.root/'t6.25').exists())

    def test_shared_controls_at_different_ages(self):
        fast = {f'fast{i}': (control, dict(opts, speed=8.))
                for i, (control, opts) in enumerate(family().values())}
        with patch.multiple(adaptive, bubble=self.simulate, assess=review, check=lambda run: None):
            self.assertEqual(adaptive.run_family(self.root, family())['end'], 12.5)
            self.calls.clear()
            self.assertEqual(adaptive.run_family(self.root, fast)['end'], 6.25)
            self.assertEqual(self.calls, [(name, end) for end in (3., 6.25) for name in fast])

    def test_one_fine_wind_extends_every_case(self):
        def event(wind, control):
            r = review(wind, control)
            if r['end'] == 6.25 and r['n'] == 128 and r['diffusivity'] == .001:
                r['events'].append('shock sonic passage')
            return r

        winds = {f'{name}-{n}': (f'{ctrl}-{n}', dict(opts, speed=4., n=n))
                 for name, (ctrl, opts) in family().items() for n in (64, 128)}
        with patch.multiple(adaptive, bubble=self.simulate, assess=event, check=lambda run: None):
            decision = adaptive.run_family(self.root, winds)
            self.assertEqual((decision['action'], decision['end']), ('stop', 12.5))
            self.assertEqual(len(set(self.calls)), 24)
            self.assertEqual(len(decision['reviews']), 4)

    def test_wrong_family(self):
        for change in [dict(speed=4.), dict(diffusivity=.003), dict(n=128), dict(end=3.), dict(cfl=.3),
                       dict(parcel_edges=np.arange(4)), dict(face_budgets=False)]:
            cases = family()
            cases['wind0'][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                adaptive.run_family(self.root, cases)
        cases = family()
        for _, opts in cases.values():
            opts['parcel_edges'] = np.array([1., 2.])
        with self.assertRaisesRegex(ValueError, 'starting at zero'):
            adaptive.run_family(self.root, cases)
        self.assertEqual(list(self.root.iterdir()), [])
