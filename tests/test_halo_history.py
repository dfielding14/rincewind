"""Redshift labels, fixed halo dynamics and time-dependent illumination."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import hydrogen
from study.halo_flow import build, incident_history, run
from study.halo_scales import Halo, cosmic_age, redshift_at


class SkyHistory(unittest.TestCase):
    def test_cosmic_clock(self):
        z = np.array([0., .1, .9, 2., 15.])
        assert_allclose(redshift_at(cosmic_age(z)), z, atol=1.e-14)
        self.assertTrue(np.all(np.diff(cosmic_age(z)) < 0.))
        with self.assertRaises(ValueError):
            redshift_at(1.001*cosmic_age(0.))
        with self.assertRaises(ValueError):
            cosmic_age(-.01)

    def test_epochs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"sky.npz"
            np.savez(path, energy=[20.], redshift=[.1, 1., 2., .9],
                     background=[[10.], [100.], [200.], [90.]])
            z, sky = incident_history(path, [20.], 1.)
            assert_array_equal(z, [1., .9, .1])
            assert_array_equal(sky[:, 0], [100., 90., 10.])
        for z in ([.1], [0., 1.], [.2, .2]):
            with self.assertRaisesRegex(ValueError, "decreasing redshifts"):
                build(Halo(1.e11), hydrogen(), .01, "both", background=0., sky_redshifts=z)

    def test_fading_sky(self):
        halo = Halo(1.e11, 1.)
        plasma = hydrogen()
        intensity = np.full(len(plasma.photon), 3.e4)
        args = dict(cells=24, annuli=6, initial="sky")
        _, control, _ = build(halo, plasma, .01, "both", background=intensity, **args)
        # A short synthetic change isolates the interpolation from gas evolution.
        end = .1 * .01 * halo.dynamical_time
        z = [1., redshift_at(halo.age + end)]
        wind, state, meta = build(halo, plasma, .01, "both", **args,
                                  background=[intensity, .5*intensity], sky_redshifts=z)
        assert_array_equal(state.U, control.U)
        assert_array_equal(state.ions, control.ions)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"halo"
            with self.assertRaisesRegex(ValueError, "ends too soon"):
                run(wind, state, meta, folder, [0., .2])
            mid = run(wind, state, meta, folder, [0., .05])
            with np.load(folder/"0.npz") as initial:
                assert_array_equal(initial["sky_spectra"], [intensity, .5*intensity])
                assert_array_equal(initial["sky_redshifts"], z)
                assert_allclose(initial["sky_ages"], [0., end])
            with np.load(folder/"0.05.npz") as m:
                self.assertNotIn("sky_spectra", m)
                assert_allclose(m["background"], .75*intensity, rtol=1.e-10)
                assert_allclose(m["sky_redshift"], redshift_at(halo.age + end/2.))
                assert_array_equal(m["redshift"], halo.redshift)
                assert_array_equal(m["wind"], np.zeros(24))
            assert_array_equal(wind.resume(folder/"checkpoint.npz").ions, mid.ions)


if __name__ == "__main__":
    unittest.main()
