"""Collisional [C II] 158 micron emission, with optional cloud trapping."""

from typing import NamedTuple

import numpy as np

from ..radiation.atoms import K_B, M_H
from ..radiation.clouds import sphere_weights

A = 2.29e-6                  # spontaneous rate, s^-1
FREQUENCY = 1.9005369e12    # Hz
ENERGY = 6.62607015e-27*FREQUENCY
WAVELENGTH = 2.99792458e10/FREQUENCY
K_KMS = ENERGY*A*WAVELENGTH**3/(8*np.pi*K_B*1.e5)   # per thin upper column


class Emission(NamedTuple):
    upper: np.ndarray       # fraction of C+ in the upper level
    escape: np.ndarray      # mean escape probability
    tau: np.ndarray         # line-center optical depth through the diameter
    power: np.ndarray       # escaping erg/s per C+


def collisions(T, ne, nHI, nH2=0., *, ortho=.75):
    """Downward rate [s^-1] at T [K], with densities in particles/cm³.

    Goldsmith et al. (2012) eqs. 40, 42 and Wiesenfeld & Goldsmith
    (2014) eqs. 1, 2. Hold each coefficient at its fit limits.
    ortho is the fraction of H₂ molecules in the ortho state.
    """
    T, ne, nHI, nH2, ortho = np.broadcast_arrays(T, ne, nHI, nH2, ortho)
    if (np.any(T <= 0.) or np.any(ortho > 1.)
            or any(np.any(~np.isfinite(x) | (x < 0.)) for x in (T, ne, nHI, nH2, ortho))):
        raise ValueError("Check temperature, collider densities and ortho fraction")
    electron = 8.7e-8*(np.clip(T, 100., 20000.)/2000.)**(-.37)
    atom = 7.6e-10*(np.clip(T, 20., 2000.)/100.)**.14
    t = np.clip(T, 20., 400.)/100.
    molecule = 1.e-10*((1.-ortho)*(4.43+.33*t) + ortho*(5.33+.11*t))
    return ne*electron + nHI*atom + nH2*molecule


def emission(T, down, *, column=0., sigma=0.):
    """Solve a two-level atom with no incident line radiation.

    Supply T [K] and total collisional de-excitation rate [s^-1].
    For a homogeneous sphere, supply the C+ diameter column [cm^-2]
    and unresolved nonthermal 1D dispersion [cm/s]. Thermal width is
    included. Assume uniform excitation and a Gaussian emission profile.
    """
    T, down, column, sigma = np.broadcast_arrays(T, down, column, sigma)
    if (np.any(T <= 0.) or any(np.any(~np.isfinite(x) | (x < 0.))
                               for x in (T, down, column, sigma))):
        raise ValueError("Need positive T and nonnegative rates, columns and widths")

    up = 2.*np.exp(-ENERGY/(K_B*T))*down

    def fraction(beta):
        return up/(up+down+A*beta)

    tau = np.zeros_like(T, dtype=float)
    beta = np.ones_like(tau)
    if np.any(column > 0.):
        b = np.sqrt(2.*(sigma**2 + K_B*T/(12.*M_H)))
        scale = A*WAVELENGTH**3*column/(8*np.pi**1.5*b)
        # Average over frequency. x is the offset in Doppler widths.
        x, w = np.polynomial.legendre.leggauss(40)
        profile = np.exp(-(4.*(x+1.))**2)
        weights = w*profile/(w @ profile)
        lo, hi = tau, 2.*scale
        for _ in range(44):
            tau = .5*(lo+hi)
            beta = sphere_weights(tau[..., None]*profile)[0] @ weights
            # Trapping increases excitation, which reduces absorption.
            grow = tau < scale*(2.-3.*fraction(beta))
            lo, hi = np.where(grow, tau, lo), np.where(grow, hi, tau)
    upper = fraction(beta)
    return Emission(upper, beta, tau, ENERGY*A*beta*upper)
