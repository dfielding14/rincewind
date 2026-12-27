"""Cooling trajectories of mixed gas at fixed thermal pressure."""

import jax.numpy as jnp
import numpy as np

from .clouds import TEMPERATURE_RTOL
from .physics import GAMMA


_CP = GAMMA/(GAMMA-1)
# Gauss-Legendre rule in u with x = sin²(pi u/2) to resolve both ends.
_u, _w = np.polynomial.legendre.leggauss(20)
_x = np.sin((1.+_u)*np.pi/4.)**2
_weights = _w*np.pi/4.*np.cos(_u*np.pi/2.)


def _path_piece(low, high, knot, rate, slope, xp):
    """Integral of T²/Lambda(T) d ln T on one power-law segment."""
    width = xp.log1p((high-low)/low)
    a = 2.-slope
    scale = xp.where(a == 0., width, xp.expm1(a*width)/xp.where(a == 0., 1., a))
    return knot**2/rate * (low/knot)**a * scale


def _area(lo, hi, cooling):
    """Integral on an accessible interval, allowing a shared upper limit."""
    knots, rates, slopes = map(jnp.asarray, (cooling.T, cooling.rate, cooling.slope))

    def piece(left, right, i):
        return _path_piece(left, right, knots[i], rates[i], slopes[i], jnp)

    if len(cooling.slope) == 1:
        area = piece(lo, hi, 0)
    else:
        i = jnp.searchsorted(knots[1:-1], lo, side="right")
        j = jnp.searchsorted(knots[1:-1], hi, side="right")
        # Integrate both edges directly, even across a very narrow break.
        area = piece(lo, jnp.where(i == j, hi, knots[i+1]), i)
        area += jnp.where(i < j, piece(knots[j], hi, j), 0.)
        T = cooling.T
        full = _path_piece(T[:-1], T[1:], T[:-1], cooling.rate[:-1], cooling.slope, np)
        prefix = np.r_[0., np.cumsum(full)]
        if np.allclose(np.diff(prefix), full, rtol=1.e-12, atol=0.):
            prefix = jnp.asarray(prefix)
            area += jnp.where(j > i+1, prefix[j]-prefix[i+1], 0.)
        else:
            # A slow segment near the cutoff can erase entire later intervals.
            k = jnp.arange(len(full))
            between = (i[..., None] < k) & (k < j[..., None])
            area += jnp.sum(jnp.where(between, full, 0.), axis=-1)
    return area


def isobaric_time(low, high, pressure, cooling):
    """Time to cool from high to low at fixed thermal pressure, in solver units.

    Integrate gamma/(gamma-1) T²/[P Lambda(T)] d ln T with T=P/rho.
    The table extends its last slope. Return infinity below the cutoff or
    without cooling, zero for an empty accessible interval.
    """
    low, high, pressure = jnp.broadcast_arrays(low, high, pressure)
    if cooling is None:
        return jnp.full(low.shape, jnp.inf)
    lo = jnp.maximum(low, cooling.cutoff)
    hi = jnp.maximum(lo, high)
    time = _CP*_area(lo, hi, cooling)/jnp.where(hi > lo, pressure, 1.)
    return jnp.where(low >= cooling.cutoff*(1.-TEMPERATURE_RTOL), time, jnp.inf)


def released_fraction(low, high, pressure, cooling, escape, deterministic=False):
    """Mean fraction of the mixture's excess enthalpy radiated before escape.

    Average the probability of reaching T over [low, high], counting zero
    below the cooling cutoff. For escape rate e and isobaric time t(T), the
    probability is 1/(1+e*t) for exponential travel times or exp(-e*t) for
    fixed travel times. Empty intervals and absent cooling release nothing.
    """
    if cooling is None:
        return jnp.zeros(jnp.broadcast_shapes(*map(jnp.shape, (low, high, pressure, escape))))
    hi = jnp.maximum(high, cooling.cutoff)
    span = jnp.maximum(hi-jnp.maximum(low, cooling.cutoff), 0.)
    accessible = span/jnp.where(span > 0., hi-low, 1.)
    scale = _CP*jnp.asarray(escape)/jnp.where(pressure > 0., pressure, 1.)
    # Integrate the linear time profile tangent at high exactly. This
    # captures the narrow emitting region even for very rapid escape.
    q = scale*span*hi/cooling.rate_at(hi)
    integral = -jnp.expm1(-q) if deterministic else jnp.log1p(q)
    # The series keeps the derivative finite and accurate at zero escape.
    small = q < 1.e-6
    series = 1.-q/2.+q**2/(6. if deterministic else 3.)
    mean = jnp.where(small, series, integral/jnp.where(small, 1., q))

    def probability(v):
        return jnp.exp(-v) if deterministic else 1./(1.+v)

    # Only the departure from the tangent needs numerical quadrature.
    T = hi[..., None] - span[..., None]*_x
    v = scale[..., None]*_area(T, hi[..., None], cooling)
    tangent = q[..., None]*_x
    # Fractional drops can round to zero on nearly coincident endpoints.
    v = jnp.where((span < 1.e-8*hi)[..., None], tangent, v)
    p = probability(v)
    mean += jnp.sum(_weights*(p-probability(tangent)), axis=-1)
    # Use the coldest sampled probability as a floor for sharp tables.
    mean = jnp.where(mean < p[..., -1], p[..., -1], mean)
    value = accessible*jnp.where(mean > 1., 1., mean)
    return jnp.where((pressure > 0.) & jnp.isfinite(q), value, 0.)
