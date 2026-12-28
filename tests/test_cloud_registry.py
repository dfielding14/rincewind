"""External prescriptions preserve the user callback contract on restart."""

from dataclasses import dataclass, field, replace
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from rincewind import clouds
from rincewind.bubble import bubble
from rincewind.cloud_laws import CloudTail
from rincewind.cloud_ratios import MixingRatios
from rincewind.clouds import Clouds, Counts, Exchange, Sizes, rates, register
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen
from rincewind.radhydro.focus import remap


@register("tests.shed", helpers=(clouds,))
@dataclass(frozen=True)
class Shed:
    fraction: float = field(default=.2, repr=False)

    def __call__(self, s, model, cooling):
        return Exchange(loss=self.fraction*model.mass*s.N/s.tcc)


@register("tests.split", kind="population")
@dataclass(frozen=True)
class Split:
    fraction: float = .1

    def __call__(self, s, model, cooling):
        return Counts(fragment=self.fraction*s.N/s.tcc)


@register("tests.tail")
@dataclass(frozen=True)
class SlowTail(CloudTail):
    scale: float = .5

    def contributions(self, s, cool):
        speed, escaped = super().contributions(s, cool)
        return self.scale*speed, escaped


def capture(fraction):
    return lambda self, s, model, cooling: Exchange(loss=fraction*s.M)


@dataclass(frozen=True)
class Hidden:
    __call__ = capture(.1)


@dataclass(frozen=True)
class HiddenTail(CloudTail):
    contributions = capture(.1)


def archive(model):
    return {"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()}


class Registration(unittest.TestCase):
    model = Clouds(.001, .3, 1.e-5, .01, law=Shed(), population=Split())

    def test_archive_and_source_identity(self):
        saved = io.BytesIO()
        np.savez(saved, **archive(self.model))
        saved.seek(0)
        with np.load(saved, allow_pickle=False) as run:
            self.assertEqual(Clouds.from_run(run), self.model)
            self.assertEqual(run["cloud_law"], "registered:tests.shed")
            source = json.loads(str(run["cloud_law_signature"]))
            self.assertEqual(source["class"], __name__+".Shed")
            for name, path in ((__name__, __file__), ("rincewind.clouds", clouds.__file__)):
                self.assertEqual(source["files"][name], sha256(Path(path).read_bytes()).hexdigest())
        ratios = MixingRatios((.5, .5), (.25, .75))
        tail = replace(self.model, law=SlowTail(ratios=ratios), population="fixed")
        self.assertEqual(Clouds.from_run(archive(tail)), tail)

    def test_registration_keeps_per_class_masses(self):
        model = replace(self.model, mass=Sizes((1., 2.), (.5, .5)), population="fixed")
        q = np.array([[1., 1., 1.]])
        C = np.tile([1., 0., .025, 0., 1.], (2, 1, 1))
        result = rates(q, C, Clouds.from_run(archive(model)), None)
        np.testing.assert_allclose(result.loss*result.tcc, [[.2], [.4]])

    def test_incomplete_or_different_archive(self):
        run = archive(self.model)
        for changes in ({"cloud_law": "registered:unknown"}, {"cloud_law_signature": ""},
                        {"cloud_law_params": "{}"}, {"cloud_law_params": '{"fraction": 0.8}'},
                        {"cloud_population_signature": run["cloud_law_signature"]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Clouds.from_run(dict(run, **changes))
        with self.assertRaisesRegex(ValueError, "original"):
            Clouds.from_run(run, law=Shed(.3))
        for key in ("cloud_law", "cloud_law_signature", "cloud_law_params"):
            incomplete = run.copy()
            del incomplete[key]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                Clouds.from_run(incomplete, law=Shed())

    def test_reject_unverifiable_or_ambiguous_registration(self):
        @dataclass(frozen=True)
        class Local:
            def __call__(self, *args):
                return Exchange()

        class Unregistered(Shed):
            pass

        @dataclass
        class Mutable:
            fraction: float = .2

        for cls, name, reason in ((Shed, "other", "already registered"),
                                  (Hidden, "tests.shed", "already registered"),
                                  (Hidden, "fb22", "already registered"),
                                  (Hidden, "hidden", "captured"),
                                  (HiddenTail, "hidden", "captured"),
                                  (Local, "local", "top-level"),
                                  (Mutable, "mutable", "frozen"),
                                  (capture(.1), "callback", "frozen")):
            with self.subTest(cls=cls), self.assertRaisesRegex(ValueError, reason):
                register(name)(cls)
        for law in (Unregistered(), Shed(float("nan")), Shed([.1]), Split()):
            with self.subTest(law=law), self.assertRaises(ValueError):
                archive(replace(self.model, law=law))

    def test_bubble_extension(self):
        args = dict(sonic=.1, energy=50., speed=5., n=16)
        whole = bubble(**args, clouds=self.model, end=.004, frames=2)
        with TemporaryDirectory() as name:
            short = bubble(**args, clouds=self.model, end=.002, frames=1, checkpoint=name)
            with self.assertRaisesRegex(ValueError, "different clouds"):
                bubble(**args, clouds=replace(self.model, law=Shed(.4)), checkpoint=name)
            resumed = bubble(**args, clouds=Clouds.from_run(short), end=.004, frames=2, checkpoint=name)
        self.assertGreater(resumed["cloud_fragmented"][-1], 0.)
        self.assertGreater(resumed["cloud_shed"][-1], 0.)
        for key in whole.keys() - {"seconds", "advance_seconds"}:
            np.testing.assert_array_equal(resumed[key], whole[key], err_msg=key)

    def test_radiating_wind_rechecks_source_and_hidden_fields(self):
        def setup(law):
            c = Clouds(0., 0., 1.e29, 7.e11, law=law, population=Split())
            return Wind([0., 1.e18, 2.e18], 1.e18, hydrogen(), mode="cie", medium=Medium(clouds=c))

        w = setup(Shed())
        initial = w.initial(1., 1.e6, 1.e6, clouds=CloudSeed(1.e-26))
        state = w.advance(initial, 1.e8)
        read = Path.read_bytes
        with TemporaryDirectory() as name:
            path = Path(name)/"wind.npz"
            w.save(state, path)
            new = setup(Shed())
            resumed = new.advance(new.resume(path), 2.e8)
            direct = w.advance(state, 2.e8)
            np.testing.assert_array_equal(resumed.U, direct.U)
            np.testing.assert_array_equal(resumed.medium.cold, direct.medium.cold)
            self.assertGreater(new.transfers(resumed)["shedding"], 0.)
            self.assertGreater(new.transfers(resumed)["splits"], 0.)
            self.assertEqual(repr(Shed()), repr(Shed(.3)))
            with self.assertRaisesRegex(ValueError, "same solver"):
                setup(Shed(.3)).resume(path)
            layered, _ = remap(w, state, (.5, .5))
            with self.assertRaisesRegex(ValueError, "same solver"):
                layered.resume(path)
            for source in (Path(__file__), Path(clouds.__file__)):
                def changed(file):
                    return read(file) + (b"\n" if file == source else b"")

                with patch.object(Path, "read_bytes", changed):
                    with self.assertRaisesRegex(ValueError, "changed since registration"):
                        w.resume(path)
                    with self.assertRaisesRegex(ValueError, "changed since registration"):
                        w.save(state, path)
                    self.assertFalse(path.with_suffix(".partial").exists())
