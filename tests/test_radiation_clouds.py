"""Poisson continuum transport at fixed ionization in a dilute two-phase wind."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radiation import EV, M_H, THRESHOLD, Units, centers, free_free, opacity
from rincewind.radiation.clouds import cloud_transport, sphere_shielding


UNITS = Units(1.e20, 1.e7, 1.4*M_H*1.e60)  # unit nH = 1 cm^-3
BINS = [10., 13.6, 24.59, 54.42, 100., 500., 1.e3]
STARS = 1.e50*np.ones(6)
HOT = [.002, .998, .004, .01, .986]
COLD = [.8, .2, .5, .4, .1]
CLEAR = [0., 1., 0., 0., 1.]


def sphere(filling=.02, radius=.03):
    """One homogeneous shell with nH = 1 and internal cloud nH = 100."""
    mass = filling*100.*4*np.pi/3
    count = filling/radius**3
    return dict(t=np.array([0., 1.]), edges=np.array([[0., 1.]]*2),
                q=np.array([[[1., 0., 1., 0.]]]*2), shell_radiated=np.array([[0.], [1.]]),
                cloud_temperature=.01, cold_U=np.array([[[mass, 0., 0., 0., count]]]*2))


def transfer(data, hot=HOT, cold=COLD, **kw):
    return cloud_transport(data, UNITS, BINS, STARS, hot_fractions=hot,
                           cold_fractions=cold, **kw)


def check_budgets(result):
    cold = result["cold_absorbed"].sum(axis=(1, 2))
    hot = result["hot_absorbed"].sum(axis=1)
    assert_allclose(result["emitted"], result["escaped"] + hot + cold, rtol=1.e-14)
    for phase in ("hot", "cold"):
        absorbed = result[phase+"_absorbed"]
        ions = result[phase+"_photoionized"]
        assert_allclose(absorbed.sum(-1), ions.sum(-1), rtol=1.e-14)
        assert_allclose(absorbed @ (EV*result["energy"]),
                        ions @ (EV*THRESHOLD) + result[phase+"_heat"], rtol=1.e-14)


class CloudTransfer(unittest.TestCase):
    def test_chord_average(self):
        # Independent area quadrature across the face of a cloud.
        x, w = np.polynomial.legendre.leggauss(100)
        u = .5*(1+x)
        t = np.r_[np.geomspace(1.e-14, 100., 60), .1]
        absorbed = (-np.expm1(-t[:, None]*u)) @ (u*w)
        assert_allclose(sphere_shielding(t), 1.5*absorbed/t, rtol=2.e-13)
        assert_allclose(sphere_shielding([0., 1.e8]), [1., 1.5e-8])

    def test_two_sources_competing_for_both_phases(self):
        result = transfer(sphere(), rays=12)
        energy = centers(BINS)
        dh = opacity(1., HOT, energy)*UNITS.length
        inside = opacity(100., COLD, energy)*UNITS.length
        dc = .02*inside*sphere_shielding(2*.03*inside)
        depth = dh + dc
        # Isotropic sources in a uniform sphere have the same mean escape
        # factor as the shielding of a sphere illuminated from outside.
        escape = np.stack((np.exp(-depth), sphere_shielding(2*depth)))
        assert_allclose(result["escaped"]/result["emitted"], escape, rtol=1.e-12)
        lost = result["emitted"]*(1-escape)
        for phase, dtau in (("hot", dh), ("cold", dc)):
            share = np.divide(dtau, depth, out=np.zeros_like(dtau), where=depth > 0)
            absorbed = result[phase+"_absorbed"].reshape(2, -1)
            assert_allclose(absorbed, share*lost, rtol=1.e-11)

    def test_photon_and_energy_budgets_by_class(self):
        data = sphere()
        other = sphere(filling=.01, radius=.1)
        data["cold_classes"] = np.stack((data["cold_U"], other["cold_U"]), axis=1)
        data["cold_U"] = data["cold_classes"].sum(axis=1)
        result = transfer(data, cold=[[COLD], [HOT]])
        assert_allclose(result["cloud_radius"][:, 0]/UNITS.length, [.03, .1])
        check_budgets(result)

    def test_distributed_stars(self):
        result = transfer(dict(sphere(), rsrc=1.), distributed=True, rays=4)
        # Stars uniformly filling the sphere have the same escape probability
        # as gas cooling uniformly throughout it.
        escape = result["escaped"]/result["emitted"]
        assert_allclose(escape[0], escape[1], rtol=1.e-14)
        check_budgets(result)

    def test_split_clouds_at_fixed_mass(self):
        base = transfer(sphere(), hot=CLEAR, cooling=None)
        split = transfer(sphere(radius=.015), hot=CLEAR, cooling=None)
        assert_allclose(split["cloud_hits"], 2*base["cloud_hits"])
        for result in (base, split):
            # Near the H I edge the clouds are nearly opaque.
            assert_allclose(result["escaped"][0, 1]/STARS[1], 1-result["covering"],
                            rtol=2.e-5)
        thin = [1.e-12, 1.-1.e-12, 0., 0., 1.]
        a = transfer(sphere(), cold=thin)
        b = transfer(sphere(radius=.015), cold=thin)
        assert_allclose(b["cold_absorbed"], a["cold_absorbed"], rtol=1.e-9)

    def test_parent_absorption(self):
        # Surface births are isotropic in solid angle. Integrate the
        # inward hemisphere over direction cosine to check the local loss.
        data = dict(sphere(), mix_shell_radiated=np.array([[0.], [1.]]))
        surface = transfer(data, mixing=free_free, surface=True)
        diffuse = transfer(data, mixing=free_free)
        mu, w = np.polynomial.legendre.leggauss(256)
        tau = .06*UNITS.length*opacity(100., COLD, centers(BINS))
        absorbed = -np.expm1(-tau[:, None]*(1+mu)/2) @ w / 4
        assert_allclose(surface["without_parent"], 0.)
        assert_allclose(surface["parent_absorbed"][0], absorbed*surface["emitted"][2])
        assert_allclose(surface["escaped"][2], (1-absorbed)*diffuse["escaped"][2])
        check_budgets(surface)

    def test_empty_clouds_and_transparent_gas(self):
        data = dict(sphere(filling=0), mix_shell_radiated=np.array([[0.], [1.]]))
        result = transfer(data, hot=CLEAR, cold=None, mixing=free_free, surface=True)
        assert_allclose(result["without_parent"], result["emitted"][2])
        assert_allclose(result["escaped"], result["emitted"])
        assert_allclose(result["cold_photo_rate"], 0.)
        assert_allclose(result["covering"], 0.)
        self.assertTrue(np.all(result["hot_photo_rate"] > 0))

    def test_invalid_snapshots(self):
        with self.assertWarnsRegex(RuntimeWarning, "dilute"):
            transfer(sphere(filling=.2))
        with self.assertRaisesRegex(ValueError, "volume"):
            transfer(sphere(filling=1.2))
        with self.assertRaisesRegex(ValueError, "preceding"):
            transfer(sphere(), frame=0)
        with self.assertRaisesRegex(ValueError, "spherical"):
            transfer(dict(sphere(), geometry_kind="tube"))
        with self.assertRaisesRegex(ValueError, "mix_shell_radiated"):
            transfer(sphere(), mixing=free_free)
        with self.assertRaisesRegex(ValueError, "mixing spectrum"):
            transfer(sphere(), surface=True)
        data = sphere()
        data["cold_U"][-1, 0, 4] = 0.
        with self.assertRaisesRegex(ValueError, "mass and count"):
            transfer(data)
