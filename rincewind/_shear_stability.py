"""Modes of a shear layer with fixed uptake and a passive cloud surface."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stability:
    """Count modes of the thermal equation. See docs/layer-stability.md.

    fixed assumes the cloud temperature is held fixed. critical is the
    dimensionless surface loss slope below which an additional mode grows.
    decreasing tests whether rho*g is nonincreasing with enthalpy.
    """

    fixed: int
    critical: float
    decreasing: bool
    marginal: bool = False

    def thermal_count(self, slope=np.inf):
        """Number of strictly growing thermal modes with transport held fixed."""
        if not slope >= 0.:
            raise ValueError("Supply a nonnegative heat loss slope")
        return self.fixed + int(slope < self.critical)

    def real_growth(self, slope=np.inf):
        """Existence of a growing real mode with live transport, or None if unknown.

        A False result leaves possible growing oscillations untested.
        """
        n = self.thermal_count(slope)
        if np.isinf(slope) and self.marginal:
            return None
        if np.isfinite(slope) and np.isclose(slope, self.critical, rtol=1.e-8, atol=1.e-10):
            return None
        if n % 2:
            return True
        if n == 0 and self.decreasing:
            return False
        return None


def decreasing(h, rho, g, lo, hi):
    """Sign of (rho*g)' for the two piecewise linear interpolants."""
    knots = np.r_[lo, h[(h > lo) & (h < hi)], hi]
    r = np.interp(knots, h, rho)
    t = np.interp(knots, h, g)
    a = r[:-1]*np.diff(t) + t[:-1]*np.diff(r)
    b = r[1:]*np.diff(t) + t[1:]*np.diff(r)
    return bool(np.all(np.maximum(a, b) <= 0.))


def response(curve, ratio, e, power, speed, length, density_decreases):
    """Shoot -f''+R_e f=0 backwards from f(1)=0, f'(1)=-1.

    Each interval has constant potential R_e. Rescaling by a positive
    number preserves the zeros and the terminal derivative ratio.
    """
    i = np.searchsorted(curve.x, np.minimum(e[:-1], e[1:]))
    V = np.asarray(.5*ratio*curve.slope[i], np.longdouble)
    k = np.sqrt(abs(V))
    # Split sinusoidal steps to avoid missing a pair of zeros.
    pieces = np.maximum(1, np.ceil(np.where(V < 0., k*length/2., 0.)).astype(int))
    step = length/pieces
    z = step*k
    a = np.where(V < 0., np.cos(z), 1.)
    # Divide the hyperbolic propagator by cosh(z) to avoid overflow.
    b = np.where(V < 0., np.sin(z), np.tanh(z))/np.where(k > 0., k, 1.)
    b = np.where(k > 0., b, step)

    f, inward = 0., 1.
    zeros, positive = 0, True
    stretch = np.where(V > 0., np.logaddexp(z, -z)-np.log(2.), 0.)
    exponent = stretch.sum()
    for i in reversed(range(len(V))):
        for _ in range(pieces[i]):
            F = a[i]*f + b[i]*inward
            D = V[i]*b[i]*f + a[i]*inward
            scale = max(abs(F), abs(D))
            if scale == 0. or not np.isfinite(scale):
                raise ValueError("Cannot resolve the static thermal perturbation")
            f, inward = F/scale, D/scale
            exponent += np.log(scale)
            if f != 0. and (f > 0.) != positive:
                zeros += 1
                positive = not positive
    critical = -float(inward/f) if f != 0. else np.inf
    marginal = abs(critical) > 1.e12
    if speed[0] == 0.:
        # E' solves the same equation. Its Wronskian with f gives
        # f(0) = E'(1)/E''(0) even near a very long cooling plateau.
        zeros = int(len(length) > curve.hot)
        slope = speed[-1]*(-1. if zeros else 1.)
        acceleration = power[0]-2.*curve.k
        if V[0] > 0. and speed[1] > 0.:
            # Recover tiny initial acceleration from the end of the
            # first segment without subtracting equal heating and loss.
            acceleration = speed[1]/b[0]
            exponent -= stretch[0]
        if slope == 0.:
            critical, marginal = np.inf, True
        elif acceleration > 0. and inward != 0.:
            value = -inward*acceleration/slope
            log = exponent+np.log(abs(value))
            size = np.exp(log) if log < np.log(np.finfo(float).max) else np.inf
            critical = float(np.copysign(size, value))
            marginal = False
    return Stability(zeros, critical, density_decreases, marginal)
