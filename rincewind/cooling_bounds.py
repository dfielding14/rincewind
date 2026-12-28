"""How fast can mixed gas radiate the energy of relative motion?

One parcel, fixed total pressure, low-density emission. The stored
motions may dissipate at any time. See docs/cooling-bounds.md.
"""

from typing import NamedTuple

import numpy as np


class CoolingTimes(NamedTuple):
    pulse: float       # All heat released at first contact
    shear: float       # Shortest time without normal stress
    isotropic: float   # Lower bound with isotropic support
    plateau: float     # Thermal enthalpy at which to release heat for shear


def _elapsed(energy, power):
    """Crossing times of intervals with piecewise linear power per gram."""
    left, right = power[:-1], power[1:]
    high, low = np.maximum(left, right), np.minimum(left, right)
    dt = np.full(len(left), np.inf)
    good = low > 0.
    high, low = high[good], low[good]
    fraction = (high-low)/high
    factor = np.ones_like(high)
    # Reciprocal logarithmic mean, including the equal-power limit.
    close = (fraction > 0.) & (fraction < .5)
    factor[close] = -np.log1p(-fraction[close])/fraction[close]
    far = fraction >= .5
    factor[far] = (np.log(high[far])-np.log(low[far]))/fraction[far]
    dt[good] = np.diff(energy)[good]/high*factor
    return dt


def _steps(energy, weight):
    """Changes in the coordinate H for a linearly interpolated weight."""
    return .5*(weight[1:]+weight[:-1])*np.diff(energy)


def _search(e, r, weight, mixed, goal):
    """Search plateaux in H. e includes mixed and goal and ends at total."""
    # An accessible plateau cannot require more than the available loss
    # of H. Invert the quadratic H on the interval containing this cut.
    h = np.r_[0., np.cumsum(_steps(e, weight))]
    i, j = np.searchsorted(e, [mixed, goal])
    low = h[i] - (h[-1]-h[j])
    cut = e[0]
    if low > 0.:
        k = np.searchsorted(h, low)-1
        slope = (weight[k+1]-weight[k])/(e[k+1]-e[k])
        d = 2.*(low-h[k])
        cut = e[k]+d/(weight[k]+np.sqrt(weight[k]**2+slope*d))
        cut = min(cut, mixed, goal)

    # Besides the knots, the product of weight and power can peak in
    # the interior. Write it as a*u²+b*u+c on each interval, 0 <= u <= 1.
    a = np.diff(weight)*np.diff(r)
    b = np.diff(weight)*r[:-1]+weight[:-1]*np.diff(r)
    inside = (a < 0.) & (b > 0.) & (b < -2.*a)
    peaks = e[:-1][inside]-.5*b[inside]/a[inside]*np.diff(e)[inside]
    x = np.unique(np.r_[cut, e[e > cut], peaks[peaks > cut]])
    w, q = np.interp(x, e, weight), np.interp(x, e, r)
    i, j = np.searchsorted(x, [mixed, goal])
    left, right = min(i, j), max(i, j)

    # For each possible plateau x, gas must traverse the temperatures
    # between max(x, mixed) and min(x, goal). Sum outward to avoid
    # subtracting long or infinite crossing times below the interval.
    dt = _elapsed(x, q)
    cross = np.zeros_like(x)
    cross[:left] = np.cumsum(dt[:left][::-1])[::-1]
    cross[right+1:] = np.cumsum(dt[right:])
    if i > j:
        cross += dt[j:i].sum()

    # Integrate from the top to retain precision for small target losses.
    step = _steps(x, w)
    above = np.r_[np.cumsum(step[::-1])[::-1], 0.]
    spare = np.minimum(above, above[right])
    extra = np.cumsum(step[:left][::-1])[::-1]
    spare[:left] -= extra
    dwell = np.zeros_like(x)
    with np.errstate(divide="ignore"):
        np.divide(spare, w*q, out=dwell, where=spare > 0.)
    best = np.argmin(cross+dwell)
    return cross[-1], cross[best]+dwell[best], x[best]


def cooling_times(energy, power, *, mixed, total, goal, theta=None):
    """Compare impulsive heating with optimal dissipation of relative motion.

    energy is thermal enthalpy plus binding per gram. power gives losses
    per gram per second at fixed confining pressure. Both are 1D arrays
    in increasing energy order. Interpolate power linearly in energy.

    Initially mixed is the thermal plus binding energy and total-mixed
    is the available nonthermal enthalpy. Stop when total enthalpy reaches
    goal. theta is thermal pressure divided by mass density on the energy
    grid. By default use 2*energy/5 for an ideal monatomic gas.

    The isotropic time is a lower bound and may be unattainable. It assumes
    power per gram scales linearly with density and 0 <= dtheta/dE <= 2/5.
    An infinite time means the corresponding descent is blocked.
    """
    E, R = np.asarray(energy, float), np.asarray(power, float)
    v = .4*E if theta is None else np.asarray(theta, float)
    if E.ndim != 1 or len(E) < 2 or R.shape != E.shape or v.shape != E.shape:
        raise ValueError("Supply energy, power and theta on the same 1D grid")
    if not (np.isfinite([E, R, v]).all() and (np.diff(E) > 0.).all()
            and (v > 0.).all() and (R >= 0.).all()):
        raise ValueError("Require increasing energy, positive theta and nonnegative power")
    tolerance = 16.*np.finfo(float).eps*np.maximum(v[1:], v[:-1])
    if np.any(np.diff(v) < -tolerance) or np.any(np.diff(v) > .4*np.diff(E)+tolerance):
        raise ValueError("Isotropic bounds require 0 <= dtheta/dE <= 2/5")
    if not (E[0] <= mixed <= total <= E[-1] and E[0] <= goal <= total):
        raise ValueError("Keep both endpoints and the mixed energy within the table")
    if goal == total:
        return CoolingTimes(0., 0., 0., mixed)

    e = np.unique(np.r_[E[E < total], mixed, goal, total])
    r = np.interp(e, E, R)
    # An exponentially suppressed emissivity can give a time beyond
    # the floating-point range. Treat that candidate as infinitely slow.
    with np.errstate(over="ignore"):
        pulse, shear, at = _search(e, r, np.ones_like(e), mixed, goal)
        _, isotropic, _ = _search(e, r, np.interp(e, E, v), mixed, goal)
    return CoolingTimes(pulse, shear, max(shear, isotropic),
                        at if np.isfinite(shear) else np.nan)
