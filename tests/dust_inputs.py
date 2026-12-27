"""Small H/C/O/Mg/Si/Fe network for dust tests. Only nuclear counts are real."""

import numpy as np

from rincewind.radiation.atoms import EV
from rincewind.radhydro.tables import plasma as build


def plasma(photon=None):
    energy = np.array([10., 20., 100., 800.]) if photon is None else np.asarray(photon)/EV
    Z = np.array([1, 6, 8, 12, 14, 26])
    n = sum(Z+1)
    zero = np.zeros((2, n))
    threshold = np.ones(n)
    threshold[np.cumsum(Z+1)-1] = 0.
    rates = dict(Z=Z, abundance=[1., 2.7e-4, 4.9e-4, 4.e-5, 3.2e-5, 3.16e-5],
                 atomic_weight=[1, 12, 16, 24, 28, 56], threshold=threshold,
                 logT=[2., 9.], energy=energy, impact=zero, recombination=zero,
                 sigma=np.zeros((n, len(energy))))
    return build(rates, np.zeros((2, n, 1+len(energy))))
