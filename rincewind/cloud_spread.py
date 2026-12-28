"""Axial motion inside one cloud on a prescribed path. See docs/cloud-spread.md."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class AxialMoments(NamedTuple):
    """Centroid offsets from the whole cloud and central moments of this gas."""
    x: float | np.ndarray
    v: float | np.ndarray
    var_x: float | np.ndarray
    cov_xv: float | np.ndarray
    var_v: float | np.ndarray


def _drift(q, h):
    size = q.var_x+h*(2.*q.cov_xv+h*q.var_v)
    return AxialMoments(q.x+h*q.v, q.v, np.maximum(0., size), q.cov_xv+h*q.var_v, q.var_v)


def _kick(q, b, k, offset=0., noise=0.):
    """Map v to b v + k x + offset and add zero-mean velocity variance."""
    width = b*b*q.var_v+k*(2.*b*q.cov_xv+k*q.var_x)
    return AxialMoments(q.x, b*q.v+k*q.x+offset, q.var_x, b*q.cov_xv+k*q.var_x,
                        np.maximum(0., width)+noise)


def _pool(p, q, z, f):
    """Combine populations of fractions z and f, either possibly tiny."""
    x, v = q.x-p.x, q.v-p.v
    return AxialMoments(z*p.x+f*q.x, z*p.v+f*q.v,
                        z*p.var_x+f*q.var_x+z*f*x*x,
                        z*p.cov_xv+f*q.cov_xv+z*f*x*v,
                        z*p.var_v+f*q.var_v+z*f*v*v)


@dataclass(frozen=True)
class CloudSpread:
    """Passive mass-weighted moments of two origins within one cloud.

    The acquired record is meaningful only for nonzero acquired_fraction.
    All fields can be arrays, with one set of moments per cloud.
    """

    original: AxialMoments
    acquired: AxialMoments
    depth: float | np.ndarray      # minus log of the surviving original fraction

    @classmethod
    def sphere(cls, radius, *, retained=1.):
        """Uniform sphere at one speed, optionally containing acquired gas."""
        r, z = np.broadcast_arrays(np.asarray(radius, float), np.asarray(retained, float))
        if not np.all((r >= 0.) & np.isfinite(r) & (z > 0.) & (z <= 1.)):
            raise ValueError("Need a finite nonnegative radius and 0 < retained <= 1")
        zero = np.zeros_like(r)
        q = AxialMoments(zero, zero, r*r/5., zero, zero)
        return cls(q, q, -np.log(z))

    @property
    def retained(self):
        return np.exp(-self.depth)

    @property
    def acquired_fraction(self):
        return -np.expm1(-self.depth)

    @property
    def total(self):
        return _pool(self.original, self.acquired, self.retained, self.acquired_fraction)

    def advance(self, dt, slip, gain, fraction, *, variance=0., drag=0., shear=0., tide=0.):
        """Advance along the prescribed path using midpoint inputs.

        slip = wind speed minus centroid speed, gain = captured mass rate
        per cold gram. Give the mean and variance of the donor fraction
        per gram captured. drag is a linear rate, shear the wind velocity
        gradient and tide the gradient of body acceleration.

        Return the new moments and extra kinetic energy per surviving resident
        gram relative to perfectly shared pickup. Unbiased stripping drops out.
        """
        fields = [np.asarray(y, float) for y in (dt, slip, gain, fraction, variance,
                                                  drag, shear, tide)]
        if not all(np.isfinite(y).all() for y in fields):
            raise ValueError("Need finite midpoint fields")
        dt, slip, gain, a, variance, drag, shear, tide, _ = np.broadcast_arrays(*fields, self.depth)
        if np.any((dt < 0.) | (gain < 0.) | (drag < 0.)):
            raise ValueError("Time step, gain and drag must be nonnegative")
        if np.any((a < 0.) | (a > 1.) | (variance < 0.) | (variance > a*(1.-a))):
            raise ValueError("Impossible mean or variance of the donor fraction")

        h = .5*dt
        k = .5*h*drag

        def force(q):
            # Implicit midpoint for dv/dt = drag*(shear*x-v) + tide*x.
            return _kick(q, (1.-k)/(1.+k), h*(tide+drag*shear)/(1.+k))

        old, other = (force(_drift(q, h)) for q in (self.original, self.acquired))
        bulk = _pool(old, other, self.retained, self.acquired_fraction)
        tau = dt*gain
        w = slip*np.exp(.5*tau)         # slip before the isolated pickup step
        r, added = np.exp(-tau), -np.expm1(-tau)

        def slip2(q):
            var = q.var_v+shear*(shear*q.var_x-2.*q.cov_xv)
            return (w+shear*q.x-q.v)**2 + np.maximum(0., var)

        def pickup(q, bias, noise):
            # If R is the fraction supplied by residents, the new speed
            # is R v + (1-R) shear x + (r-R) w. Here bias = mean(R)-r.
            return _kick(q, r+bias, (added-bias)*shear, -bias*w, noise*slip2(q))

        # Both resident origins sample the same distribution of R.
        bias = -np.exp(-(1.-a)*tau)*np.expm1(-a*tau)
        t = a*(1.-a)-variance            # mean of X(1-X) per captured gram
        noise = -np.exp(-(2.*(1.-a)-t)*tau)*np.expm1(-t*tau)
        original = pickup(old, bias, noise)
        previous = pickup(other, bias, noise)

        # The fresh donor samples the same sites. Infer its moments of R
        # from the total mean r and variance r*bias, then pool positively.
        denom = np.where(added > 0., added, 1.)
        delta = bias/denom
        fresh_var = np.maximum(0., r*(delta*(1.-delta)-noise/denom))
        # Avoid cancellation for a narrow incident spectrum on a tiny step.
        slope = .5*a*(1.-a)**2*(2.-a) + variance*(3.*a-a*a-2.5-.5*variance)
        fresh_var = np.where(tau < 1.e-8, variance+tau*slope, fresh_var)
        fresh = pickup(bulk, -r*delta, fresh_var)
        depth = self.depth+tau
        norm = np.where(depth > 0., -np.expm1(-depth), 1.)
        kept = np.where(depth > 0., r*self.acquired_fraction/norm, 1.)
        acquired = _pool(previous, fresh, kept, added/norm)
        result = CloudSpread(_drift(force(original), h), _drift(force(acquired), h), depth)
        return result, .5*bias*slip2(bulk)
