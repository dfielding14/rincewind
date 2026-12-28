"""Export two snapshots of a uniform hydrogen and oxygen halo."""

import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import radial
from study.halo_catalogue import write_catalogue
from study.halo_scales import KPC, scaled_plasma


class HaloCatalogue(unittest.TestCase):
    def test_export(self):
        # All oxygen is O VI. One transparent band carries all the light.
        tables = dict(Z=[1, 8], abundance=[1., 1.e-4], atomic_weight=[1., 16.],
                      logT=[2., 7.], energy=[30.], threshold=[13., 0.] + [20.]*8 + [0.],
                      sigma=np.zeros((11, 1)), impact=np.zeros((2, 11)),
                      recombination=np.zeros((2, 11)), emission=np.ones((2, 11, 2))*1.e-23)
        net = scaled_plasma(tables, .5)
        R = 100.*KPC
        edge = np.array([.001, .01, 1.])*R
        x = np.zeros((2, 11))
        x[:, [0, 7]] = 1.
        snapshot = dict(
            rs=.01*R, r200=R, time=0., mass_msun=1.e11, redshift=0., metallicity=.5,
            initial="cie", sky_model="", sky_redshift=-1., refine=1., floor=0., steps=0,
            edge=edge, annuli=[0., R], volume=radial.volumes(edge), radius=radial.centers(edge),
            density=np.ones(2)/net.nuclei[0], fractions=x, temperature=np.ones(2)*1.e5,
            ne=np.ones(2)*2.5e-4, background=[0.], mdot=1., flow=-np.ones((3, 4)),
            budget_boundary=np.zeros((2, 5)), budget_floor_heat=0.,
        )
        with TemporaryDirectory() as tmp:
            table = Path(tmp)/"table.npz"
            np.savez(table, **tables)
            out = Path(tmp)/"catalogue"
            runs = [Path(tmp)/mode for mode in ("adiabatic", "self")]
            for run in runs:
                run.mkdir()
                np.savez(run/"0.npz", mode=run.name, **snapshot)
            write_catalogue(table, runs, out)
            with (out/"evolution.csv").open() as stream:
                control, active = list(csv.DictReader(stream))
            with gzip.open(out/"columns.csv.gz", "rt") as stream:
                chords = list(csv.DictReader(stream))
        self.assertEqual(float(control["net_bolometric_erg_s"]), 0.)
        assert_allclose(float(active["net_bolometric_erg_s"]),
                        float(control["plasma_bolometric_erg_s"]))
        assert_allclose(float(active["OVI_mean"]), (4./3)*R*(1.-.001**3)*5.e-5)
        assert_allclose(float(chords[0]["HI"]), 2*(R-edge[0]))
        for row in chords:
            assert_allclose(float(row["OVI"]), float(row["H"])*5.e-5)
