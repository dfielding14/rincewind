"""Host-side tables for cold graphite charging. See docs/grain-charge.md."""

from functools import lru_cache

import numpy as np

from .optics import _CARBON, _SILICATE, _graphite, _index


# Coordinates are ln(tau), ln(ion current) and ln(1 + scaled photon current).
LOW = np.log([1.e-4, .003, 1.])
HIGH = np.log([18., .1, 3201.])
SHAPE = (97, 13, 97)


def photo_yield(radius, energy):
    """Electrons per photon absorbed by neutral graphite, WD01 (2), (8)–(16).

    Inputs are radius [cm] and photon group energy [eV]. The work
    function is 4.4 eV and the electron escape length is 10 Å.
    """
    a = np.asarray(radius)[:, None]*1.e8
    E = np.asarray(energy)
    excess = np.maximum(E - 4.4 - (.5 + .6/a)*14.4/a, 0.)
    theta = excess + 14.4/a
    y0 = .009/(.037 + (4.4/theta)**5)
    u = excess/theta
    y2 = u**2*(3. - 2.*u)

    return np.minimum(y0*enhancement(a, E), 1.)*y2


def enhancement(a, E, silicate=False):
    """Finite-grain enhancement of photoemission for radius [Å] and energy [eV]."""
    if silicate:
        k = _index(E, _SILICATE).imag
    else:
        p = _graphite(E, a*1.e-8, True)
        s = _graphite(E, a*1.e-8, False)
        k = np.where(E >= 44., _index(E, _CARBON).imag, (p.imag + 2.*s.imag)/3.)
    beta = 4.*np.pi*a*k*E/12398.42

    def geometry(x):
        y = np.maximum(x, .001)
        return np.where(x < .001, x*(1./3. - x/12. + x*x/60.),
                        1. - 2.*(y + np.expm1(-y))/y**2)

    return geometry(beta + a/10.)/geometry(beta)


def _root(residual):
    """Positive zero in (0,2) of a function positive at zero."""
    lo, hi = 0., 2.
    for _ in range(36):
        y = .5*(lo + hi)
        low = residual(y) > 0.
        lo, hi = np.where(low, y, lo), np.where(low, hi, y)
    return .5*(lo + hi)


def _rates(tau, m):
    """Log thermal rates of a positive ion at charges -m to m (DS87)."""
    z = np.arange(1., m+1.)
    # y = (r/a)^2 - 1 at the top of the repulsive barrier.
    y = _root(lambda x: 1. + 2.*x - z*x**2*np.sqrt(1. + x))
    barrier = (1. + 1.5*y)/(y**2*(1. + y))
    u, w = np.polynomial.laguerre.laggauss(16)

    def orbit(charge, energy):
        return _root(lambda x: 1. + x**2*(charge/np.sqrt(1. + x) - 2.*energy))

    # Integrate the derivative of energy times the collision cross section.
    # Its value is 1 + y at the limiting orbit for that incident energy.
    y0 = orbit(-z, 0.)
    offset = z*np.sqrt(1. + y0) + .5/y0
    down = 1. + orbit(-z[:, None], tau*u) @ w + offset/tau
    up = 1. + orbit(z[:, None], barrier[:, None] + tau*u) @ w
    neutral = 1. + np.sqrt(np.pi/(2.*tau))
    return np.r_[np.log(down[::-1]), np.log(neutral), np.log(up) - barrier/tau]


def _average(tau, ion, photon):
    """Average the impact rate over the stationary charge distribution."""
    j = _rates(tau, int(40 + 24*tau))
    # f(Z+1) / f(Z) = (ion capture + photoemission) / electron capture.
    current = ion[..., None]*np.exp(j[:-1]) + photon[..., None]
    ratio = np.log(np.maximum(current, 1.e-300)) - j[-2::-1]
    logp = np.cumsum(ratio, axis=-1)
    logp = np.concatenate((np.zeros_like(logp[..., :1]), logp), axis=-1)
    p = np.exp(logp - logp.max(axis=-1, keepdims=True))
    return (p @ np.exp(j))/p.sum(axis=-1)


@lru_cache(maxsize=1)
def table():
    """Logarithm of the C+ impact rate relative to geometric impacts."""
    tau, ion, scaled = (np.exp(np.linspace(lo, hi, n))
                        for lo, hi, n in zip(LOW, HIGH, SHAPE))
    values = [_average(t, ion[:, None], .01*(scaled-1.)*(1.+1./t)) for t in tau]
    return np.log(np.maximum(values, 1.e-30))
