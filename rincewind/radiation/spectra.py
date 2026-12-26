"""Example source spectra. Group edges are in eV, rates in photons per second."""

import numpy as np

from .atoms import EV, K_B, THRESHOLD


def groups(bins=4):
    """Logarithmic groups from the H I edge to 1 keV, split at both He edges.

    Use bins subdivisions in each of the first two intervals and 4*bins
    above the He II edge to keep similar fractional widths throughout.
    """
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    h, he, he_plus = THRESHOLD
    return np.concatenate((np.geomspace(h, he, bins+1)[:-1],
                           np.geomspace(he, he_plus, bins+1)[:-1],
                           np.geomspace(he_plus, 1.e3, 4*bins+1)))


def _edges(edges_eV):
    edges = np.asarray(edges_eV, float)
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges))
            or edges[0] <= 0 or not np.all(np.diff(edges) > 0)):
        raise ValueError("Need increasing, positive, finite group edges in eV")
    return edges


def centers(edges_eV):
    """Representative photon energy in eV for each group."""
    edges = _edges(edges_eV)
    return np.sqrt(edges[:-1]*edges[1:])


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)


def blackbody(edges_eV, temperature, photons):
    """Planck photon spectrum at temperature (K), normalized inside these edges.

    The sum of the group rates is photons (s^-1). The stellar power computed
    using group centers approximates the continuous in-band Planck integral.
    """
    edges = _edges(edges_eV)
    if (np.ndim(temperature) or not np.isfinite(temperature) or temperature <= 0
            or np.ndim(photons) or not np.isfinite(photons) or photons < 0):
        raise ValueError("Need a positive temperature and nonnegative photon rate")

    # Integrate x^2/(exp(x)-1) in x = E/(kT) by Gauss-Legendre quadrature.
    # Scale out exp(-x_min) to resolve even a very faint Wien tail. Beyond
    # 50 kT above each lower edge the remaining integral is negligible.
    kT = (K_B/EV)*temperature
    lo = edges[:-1]/kT
    half = .5*np.minimum(np.diff(edges)/kT, 50.)
    x = lo[:, None] + half[:, None]*(1.+_NODES)
    density = x**2 * np.exp(lo[0]-x) / (-np.expm1(-x))
    counts = half*(density @ _WEIGHTS)
    return photons*(counts/counts.sum())


def free_free(edges_eV, temperature, luminosity):
    """Distribute bolometric shell luminosities using thermal bremsstrahlung.

    temperature (K) and luminosity (erg/s) have one value per shell. Assume
    a constant Gaunt factor, so dL/dE = L exp(-E/kT)/kT. Return an array of
    photon rates indexed by shell and group. Multiplying by the center energy
    in erg recovers the integrated power of each group. Power outside the
    edges is omitted. This template lacks recombination continua and lines.
    """
    edges = _edges(edges_eV)
    T = np.atleast_1d(np.asarray(temperature, float))
    L = np.atleast_1d(np.asarray(luminosity, float))
    if (T.ndim != 1 or L.shape != T.shape or not np.all(np.isfinite(T) & (T > 0))
            or not np.all(np.isfinite(L) & (L >= 0))):
        raise ValueError("Need positive temperatures and nonnegative luminosities per shell")

    kT = (K_B/EV)*T[:, None]
    # exp(-lo/kT) - exp(-hi/kT), accurate even in very narrow groups.
    fraction = np.exp(-edges[:-1]/kT) * (-np.expm1(-np.diff(edges)/kT))
    return L[:, None]*fraction / (EV*centers(edges))
