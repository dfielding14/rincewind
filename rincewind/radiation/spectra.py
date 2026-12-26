"""Stellar and cooling spectra. Group edges are in eV, rates in photons per second."""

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


def _shells(temperature, luminosity):
    T = np.atleast_1d(np.asarray(temperature, float))
    L = np.atleast_1d(np.asarray(luminosity, float))
    if (T.ndim != 1 or L.shape != T.shape or not np.all(np.isfinite(T) & (T > 0))
            or not np.all(np.isfinite(L) & (L >= 0))):
        raise ValueError("Need positive temperatures and nonnegative luminosities per shell")
    return T, L


def free_free(edges_eV, temperature, luminosity):
    """Distribute bolometric shell luminosities using thermal bremsstrahlung.

    temperature (K) and luminosity (erg/s) have one value per shell. Assume
    a constant Gaunt factor, so dL/dE = L exp(-E/kT)/kT. Return an array of
    photon rates indexed by shell and group. Multiplying by the center energy
    in erg recovers the integrated power of each group. Power outside the
    edges is omitted. This template lacks recombination continua and lines.
    """
    edges = _edges(edges_eV)
    T, L = _shells(temperature, luminosity)
    kT = (K_B/EV)*T[:, None]
    # exp(-lo/kT) - exp(-hi/kT), accurate even in very narrow groups.
    fraction = np.exp(-edges[:-1]/kT) * (-np.expm1(-np.diff(edges)/kT))
    return L[:, None]*fraction / (EV*centers(edges))


class Tabulated:
    """Cooling spectrum for evolve() from group-integrated line and continuum power.

    Supply group edges bins [G+1] in eV, increasing temperature [M] in K,
    and power_fraction [M,G]. Each row gives fractions of the bolometric
    power. Any remainder stays outside the modeled spectrum. Fractions
    vary linearly with log10(T). Emitting shells must lie within the table
    unless extend=True holds the first and last spectra fixed beyond it.
    """

    def __init__(self, bins, temperature, power_fraction, *, extend=False):
        self.bins = _edges(bins).copy()
        T = np.array(temperature, float)
        f = np.array(power_fraction, float)
        if (T.ndim != 1 or not T.size or not np.all(np.isfinite(T) & (T > 0))
                or not np.all(np.diff(T) > 0)):
            raise ValueError("Need increasing, positive, finite table temperatures")
        if (f.shape != (T.size, self.bins.size-1) or not np.all(np.isfinite(f) & (f >= 0))
                or np.any(f.sum(axis=1) > 1.+1.e-14)):
            raise ValueError("Need nonnegative power fractions [M,G] summing to at most one per row")
        self.temperature, self.power_fraction = T, f
        self.extend = extend

    def __call__(self, bins, temperature, luminosity):
        """Return group photon rates [N,G] for shell temperatures (K) and powers (erg/s)."""
        if not np.array_equal(bins, self.bins):
            raise ValueError("Group edges must match the cooling spectrum table")
        T, L = _shells(temperature, luminosity)
        outside = (T < self.temperature[0]) | (T > self.temperature[-1])
        if not self.extend and np.any(outside & (L > 0)):
            raise ValueError("Emitting shell temperature lies outside the cooling spectrum table")

        # The same interpolation weights for every group preserve the row sum.
        x, knots = np.log10(T), np.log10(self.temperature)
        fraction = np.column_stack([np.interp(x, knots, g) for g in self.power_fraction.T])
        return L[:, None]*fraction / (EV*centers(self.bins))
