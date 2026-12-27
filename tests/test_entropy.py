"""Per-parcel entropy accounting even if the mass grid moves."""

import unittest

import numpy as np

from rincewind.entropy import entropy_audit, entropy_loss_limit
from rincewind.geometry import Tabulated, describe
from rincewind.physics import Cooling, GAMMA


def manufactured(z, density=1., *, mass=None, flux=None, cooling=None):
    """Unit mass exterior cells with a chosen entropy variable and density."""
    z = np.asarray(z, float)
    rho = np.broadcast_to(density, z.shape)
    p = rho*(z*rho)**(GAMMA-1)
    mass = np.ones_like(z) if mass is None else np.asarray(mass)
    # Include a fixed source cell between r=.5 and r=1.
    q = np.ones((len(z), z.shape[1]+1, 4))
    q[:, 1:, 0], q[:, 1:, 2], q[:, 1:, 3] = rho, p, 0.
    U = np.ones_like(q)
    U[:, 1:, 0] = mass
    launch = np.zeros((len(z), 4))
    if flux is not None:
        launch[:, 0] = flux
    edges = np.column_stack((np.full(len(z), .5), np.ones(len(z)),
                             (1.+3/(4*np.pi)*np.cumsum(mass/rho, axis=1))**(1/3)))
    return dict(q=q, U=U, edges=edges, rsrc=1., vc=0., gamma=GAMMA,
                t=np.arange(len(z)), launch_flux=launch, cooling=cooling,
                conductivity=0., diffusivity=0., spitzer=0.)


class EntropyBound(unittest.TestCase):
    def test_flat_tube_uses_midpoint_potential(self):
        run = manufactured([[5], [2]])
        run.update(describe(Tabulated(1., [1., 2.], [1., 1.])))
        run["edges"][:, -1] = 2.
        run["vc"] = 1.
        theta = 2**(GAMMA-1) + (GAMMA-1)*np.log(1.5)
        self.assertAlmostEqual(entropy_audit(run)["upper"][-1], theta**(1/(GAMMA-1)))

    def test_extrema_from_cutoff_interior_knot_and_extrapolation(self):
        self.assertAlmostEqual(entropy_loss_limit(Cooling.power_law(2., -2/3, .5)),
                               2*.5**(-1/6))
        table = [[1., 2.], [4., 3.], [16., .1]]
        self.assertAlmostEqual(entropy_loss_limit(table), 6.)
        self.assertEqual(entropy_loss_limit(None), 0.)
        self.assertEqual(entropy_loss_limit(np.empty((0, 2))), 0.)
        self.assertEqual(entropy_loss_limit([[1., 1.], [2., 1.]]), np.inf)
        self.assertAlmostEqual(entropy_loss_limit(Cooling.power_law(3., -.5, .2)), 3.)

    def test_allow_adiabatic_expansion_below_cutoff_and_exact_cooling(self):
        # Lambda=T^(-1/2) gives dZ/dt=-1 above Tcut=1 and zero below.
        # First expands while below cutoff, second cools above cutoff,
        # third gains entropy, and last loses more than the bound.
        run = manufactured([[8, 5, 9, 5], [8, 4, 50, 3.95]],
                           density=[[.1, 1, 1, 1], [.001, .7, 1, 1]],
                           cooling=Cooling.power_law(1., -.5, 1.))
        result = entropy_audit(run, buffer=0)
        np.testing.assert_array_equal(result["violated"], [False, False, False, False, True])
        np.testing.assert_allclose(result["floor"][1:], [7, 4, 8, 4])

    def test_track_total_mass_and_reject_new_launch_gas(self):
        # A fresh, low-entropy unit of wind enters at the inner face.
        # Original first cell has the same entropy regardless of wind fraction.
        run = manufactured([[3, 5, 7, 9], [.01, 3, 5, 7]], flux=[57., 58.])
        run["q"][1, 1, 3] = 1.
        run["q"][:, 2, 3] = .25
        result = entropy_audit(run, buffer=0)
        np.testing.assert_array_equal(result["checked"], [False, False, True, True, True])
        self.assertFalse(result["violated"].any())
        # Lost label at an intermediate stop remains ineligible after return.
        run = manufactured([[5, 5, 5], [5, 5, 5], [1, 1, 1]], flux=[0., -1., 0.])
        np.testing.assert_array_equal(entropy_audit(run)["violated"], [False, False, True, True])

    def test_whole_cell_overlap_neighbor_buffer_and_potential(self):
        run = manufactured([[.25, 2, 2, 2], [1, 1, 1, 2]], mass=[[1, 1, 1, 1], [.9, .9, 1.2, 1]])
        # Partial overlap with the low-entropy initial cell excludes cell 2.
        np.testing.assert_array_equal(entropy_audit(run, buffer=0)["violated"],
                                      [False, False, False, True, False])
        self.assertFalse(entropy_audit(run)["violated"].any())
        run["vc"] = 10.
        result = entropy_audit(run, buffer=0)
        self.assertTrue(np.all(result["upper"] > result["observed"]))
        self.assertFalse(result["violated"].any())

    def test_cell_pressure_limits_mass_that_can_satisfy_floor(self):
        # Let 60% of the mass occupy all the volume at the initial Z.
        # Assign zero internal energy and vanishing volume to the rest.
        # This limiting case saturates the bound.
        z = 8.
        run = manufactured([[z], [z*.6**(GAMMA/(GAMMA-1))]])
        result = entropy_audit(run, rtol=0.)
        np.testing.assert_allclose(result["mass_deficit"], [0., .4])

    def test_reject_active_transport_and_unbounded_loss(self):
        run = manufactured([[1, 1, 1], [1, 1, 1]])
        for change in (dict(conductivity="callable"), dict(diffusivity=.5), dict(cold_U=[]),
                       dict(cooling=[[1., .2], [2., .2]])):
            with self.assertRaises(ValueError):
                entropy_audit(dict(run, **change))
        run.update(turbulence_names=["seed", "mixing"], turbulence_parameters=[1., .2],
                   turbulent_mach2=np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            entropy_audit(run)
        run["turbulence_parameters"][0] = 0
        self.assertFalse(entropy_audit(run)["violated"].any())
        run["turbulent_mach2"][0, 0] = .01
        with self.assertRaises(ValueError):
            entropy_audit(run)
        run["turbulence_parameters"][1] = 0
        self.assertFalse(entropy_audit(run)["violated"].any())
        run.update(turbulence_names=["fraction", "mixing"], turbulent_energy=np.ones((2, 4)))
        self.assertFalse(entropy_audit(run)["violated"].any())
        run["turbulence_parameters"][1] = .1
        with self.assertRaisesRegex(ValueError, "transport"):
            entropy_audit(run)
