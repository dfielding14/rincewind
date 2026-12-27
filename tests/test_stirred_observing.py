"""Cloud geometry and instantaneous spectra from a wind with hot eddies."""

import io
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.absorption import absorption
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, Sizes, sphere_measure
from rincewind.emission import emission, shell_luminosity
from rincewind.geometry import Flared, describe
from rincewind.observables import Units, snapshot
from rincewind.radiation import cloud_transport, free_free
from rincewind.radiation.axis import axis_transmission
from rincewind.radiation.resonance import SI1260, _Wind

UNITS = Units(1., 100., 1.e6)
V = 4*np.pi/3
R = np.array([.01, .02])
M = np.array([.1, .2])


def archive(law="fb22"):
    """Two comoving classes. Thermal pressure is fixed as total pressure rises eightfold."""
    masses = V*R**3*100.
    model = Clouds(0., 0., Sizes(masses, [.5, .5]), .01, law=law)
    cold = np.column_stack((M, 0*M, .025*M, 0*M, M/masses))[:, None, :]
    return dict(t=[0., 1.], edges=[[0., 1.]]*2, q=[[[1., 0., 1., 0.]]]*2,
                cold_classes=np.stack([cold, cold]), cooling=[[.01, .01], [.1, .1]],
                pressure_total=[[1.], [8.]], turbulent_energy=[[0.], [10.5*V]],
                turbulent_length=[[0.], [.04]], sigma=[[0.], [np.sqrt(7.)]],
                shell_radiated=[[0.], [1.]], mix_shell_radiated=[[0.], [2.]],
                **{"cloud_"+k: v for k, v in model.metadata().items()})


class StirredObserving(unittest.TestCase):
    def test_line_columns_and_widths(self):
        data = archive()
        confined = dict(data, cloud_confinement=True)
        assert_allclose(snapshot(data, cloud_class=0).radius, R[0])
        assert_allclose(snapshot(confined, cloud_class="all").radius[:, 0], R/2)
        args = dict(units=UNITS, ion_per_h=1.e-14)
        a, b = (absorption(run, [-20., 0., 20.], line=SI1260.line, **args)
                for run in (data, confined))
        # Fewer hits of larger columns preserve the optically thin equivalent width.
        assert_allclose(b["mean_hits"], a["mean_hits"]/4)
        assert_allclose(b["ew_angstrom"], a["ew_angstrom"], rtol=1.e-5)
        assert_allclose(b["dnh_dv"].sum()*20., b["nh"])
        w = _Wind.from_run(confined, pair=SI1260, **args)
        quiet = _Wind.from_run(confined, pair=SI1260, frame=0, **args)
        assert_allclose(w.tau, 4*quiet.tau)
        self.assertEqual(w.b, quiet.b)
        self.assertEqual(w.sigma, 0.)

    def test_continuum_and_tube_keep_hot_gas_thermal(self):
        data = archive()
        confined = dict(data, cloud_confinement=True)
        args = UNITS.to_radiation(), [13.6, 54.42, 100.], [1.e50, 1.e48]
        a, b = (cloud_transport(run, *args, mixing=free_free) for run in (data, confined))
        assert_allclose(b["cold_nH"], 8*a["cold_nH"])
        assert_allclose(b["cloud_filling"], a["cloud_filling"]/8)
        assert_allclose(b["hot_temperature"], a["hot_temperature"])
        assert_allclose(b["emitted"], a["emitted"])
        tube = Flared(.3, .5, omega=2.)
        scale = tube.moments(0., 1.)[0]/V
        column = dict(confined, cold_classes=data["cold_classes"]*scale,
                      turbulent_energy=np.asarray(data["turbulent_energy"])*scale, **describe(tube))
        ray = axis_transmission(column, *args)
        assert_allclose(ray["covering"], b["covering"])
        assert_allclose(ray["transmitted_per_sr"], b["escaped"][0]/(4*np.pi))

    def test_wake_and_dropout_in_saved_frames(self):
        data = dict(archive(), cloud_confinement=True, wake_fraction=.6,
                    wake_length=3., wake_entrainment=.23, wake_shed_fraction=.1)
        file = io.BytesIO()
        np.savez(file, **data)
        file.seek(0)
        with np.load(file) as run:
            assert_allclose(shell_luminosity(run, units=UNITS, frame=0), 0.)
            out = emission(run, [0., 1.], [-1., 1.], units=UNITS,
                           hot_fraction=1., cold_emissivity=1.e-26)
        # Slow cooling at Tmix=.1. At zero slip the stirring comes entirely from the wake.
        rate = .23*np.sqrt(21.)*((R/2)/.04)**(1/3)/(R/2)
        grow = 6*M/np.sqrt(800.)*np.sqrt(rate*(2/3)*.1/.01)
        power = grow.sum()*(2.5*.99 + 10.5)*UNITS.luminosity_erg_s
        assert_allclose(out["shell_luminosity"][:, 0],
                        [power, V*UNITS.luminosity_erg_s, 1.e-26*UNITS.length_cm**3*M.sum()/800])
        assert_allclose(out["outside_velocity"], 0.)
        assert_allclose(shell_luminosity(dict(data, wake_entrainment=0.), units=UNITS), 0.)
        # Strong confinement alone cannot activate exchange at thermal equality.
        data["q"][-1] = [[1., 0., .01, 0.]]
        data["pressure_total"][-1] = [7.01]
        assert_allclose(shell_luminosity(data, units=UNITS), 0.)

    def test_interface_uses_three_dimensional_speed_without_wake(self):
        data = archive("turbulent-interface")
        rate = .1*np.sqrt(21.)/(.6*R)
        grow = 6*M/10*np.sqrt(rate*(2/3)*.1/.01)
        power = grow.sum()*(2.5*.99 + 10.5)*UNITS.luminosity_erg_s
        assert_allclose(shell_luminosity(data, units=UNITS)[0], power)

    def test_stretched_interface_preserves_spherical_silhouette(self):
        data = dict(archive(MixingParcel(stretch=1.)), cloud_confinement=True)
        with self.assertRaisesRegex(ValueError, "cloud_surface"):
            shell_luminosity(data, units=UNITS)
        area = np.asarray(sphere_measure(data["cold_classes"]))
        data.update(cloud_surface=area)
        stretched = dict(data, cloud_surface=area.copy())
        stretched["cloud_surface"][-1, 1] *= 3
        for i, factor in enumerate((1., 3.)):
            args = dict(units=UNITS, mix_fraction=np.eye(2)[i, :, None],
                        hot_fraction=1., cold_emissivity=1.e-26)
            a, b = (shell_luminosity(run, **args)[:, 0] for run in (data, stretched))
            self.assertGreater(a[0], 0.)
            assert_allclose(b, a*[factor, 1., 1.])
        a, b = (absorption(run, [-10., 10.], units=UNITS, line=SI1260.line, ion_per_h=1.e-6)
                for run in (data, stretched))
        assert_allclose(b["covering"], a["covering"])
        assert_allclose(b["ew_angstrom"], a["ew_angstrom"])

    def test_incomplete_confinement_metadata(self):
        data = dict(archive(), cloud_confinement=False)
        del data["pressure_total"]
        assert_allclose(snapshot(data, cloud_class=0).cloud_pressure, 1.)
        data["cloud_confinement"] = True
        with self.assertRaisesRegex(ValueError, "pressure_total"):
            snapshot(data, cloud_class=0)
