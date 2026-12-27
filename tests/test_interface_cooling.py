"""Check pressure-dependent CIE line losses against the direct level solve."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import capture, charge, fine, line_cooling, plasma
from rincewind.radiation.atoms import K_B
from test_radhydro_fine import example


def atom():
    """Three levels of C I with half the gas-phase carbon in C II."""
    rates, power, levels = example()
    rates["impact"] = rates["impact"].copy()
    rates["impact"][:, 5] = rates["recombination"][:, 6] = 1.e-12
    power[:, 5] = power[:, 6]
    rates["cool_H0"][:, 5] = rates["cool_H0"][:, 6]
    rates["cool_He0"] = .4*rates["cool_H0"]
    levels["reference"][:, 0, 2] = .4*levels["reference"][:, 0, 1]
    levels.update(index=[5], A=[[1.e-7, 1.e-9, 3.e-7]], dE=[[1.e-14, 3.e-14, 2.e-14]],
                  g=[[3., 5., 5./3.]])
    levels["k"][:, 0, :, :] = [[2.e-7, 8.e-10, 3.e-10], [1.e-7, 3.e-10, 4.e-10],
                                [4.e-7, 6.e-10, 2.e-10]]
    return plasma(rates, power, fine_structure=levels)


class CoolingLines(unittest.TestCase):
    def test_reference_subtraction_and_level_balance(self):
        net = atom()
        grid = capture.table(net)
        rest, lines = line_cooling.prepare(net, grid)
        # Include a tapered interval, uncorrected hot knots and depleted C.
        abundance = np.array([[1., 1., .2], [1., 1., 1.], [1., 1., 0.]])
        theta = abundance @ grid.theta.T
        electrons = abundance @ grid.electrons.T
        P = K_B*np.array([1., 1.e10, 1.e5])
        new = jax.jit(line_cooling.emission)(lines, P, theta, electrons, abundance)
        def loss(g):
            return (abundance @ g.power.T)*electrons + abundance @ g.neutral.T
        at = charge.interval(net.logT, 10.**grid.logT)
        ions = net.weight*np.array([1., 0., 1., 0., 0., .5, .5, 0., 0., 0., 0., 0.])
        for i, metals in enumerate(abundance):
            rho = P[i]/theta[i]
            number = rho[:, None]*ions*metals[net.element]
            T, row, colliders, taper = fine.conditions(net, at, number, rho*electrons[i])
            emitted, ref = fine.radiation(net.fine_structure, T, row, colliders)
            scale = taper*number[:, 5]/rho**2
            assert_allclose(new[i], scale*emitted.sum((1, 2)), rtol=1.e-12)
            assert_allclose(loss(rest)[i]+scale*ref[:, 0], loss(grid)[i], rtol=1.e-12)
        assert_allclose(new[-1], 0.)
        self.assertTrue(np.all(lines.coefficients >= 0.))
        self.assertTrue(np.all(rest.neutral >= 0.))
        self.assertTrue(np.all(rest.power >= 0.))

    def test_invalid_reference(self):
        net = atom()
        grid = capture.table(net)
        with self.assertRaisesRegex(ValueError, "fine_structure"):
            line_cooling.prepare(net._replace(fine_structure=None), grid)
        with self.assertRaisesRegex(ValueError, "reference"):
            line_cooling.prepare(net, grid._replace(power=grid.power*0.))
