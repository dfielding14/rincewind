"""Minimum inventories in a steady radiating layer. See docs/shear-drive.md."""

import numpy as np


def _segments(h, left, right):
    """Split each thermal interval at table knots. i labels the parent interval."""
    first = np.searchsorted(h, left, "right") - 1
    first = np.clip(first, 0, len(h)-2)
    last = np.minimum(np.searchsorted(h, right), len(h)-1)
    count = np.maximum(1, last-first)
    start = np.cumsum(count)-count
    i = np.repeat(np.arange(len(first)), count)
    j = first[i] + np.arange(len(i))-start[i]
    x = np.maximum(left[i], h[j])
    y = np.minimum(right[i], h[j+1])
    return i, start, np.stack([x, y])


def _roots(e, k, slope=1.):
    """Enclose the interval where slope*Y - k*Y² exceeds e."""
    q = slope+np.sqrt(np.maximum(0., slope**2-4.*k*e))
    return 2.*e/q, q/(2.*k) if k else np.ones_like(e)


def _bounds(e, k, h, rho, light, quench, scale, strength, pivot, late):
    """Maximum loss per interval and minimum density up to each threshold."""
    a, b = e[:-1], e[1:]
    left, right = _roots(a, k)
    right = np.minimum(right, np.where(b <= pivot, late, 1.))
    lo, hi = strength
    lower, upper = lo*(1.-right), hi*(1.-left)
    i, start, x = _segments(h, a*(1.-upper), b*(1.-lower))

    r = np.interp(x, h, rho)
    random = np.maximum(a[i]*lower[i], a[i]-x[1])
    ratio = (1.+scale*random*r.min(0))**-2
    L = ratio*np.interp(x, h, light) + (1.-ratio)*np.interp(x, h, quench)
    top = np.maximum.reduceat(L.max(0), start)

    # Specific volume 1/r(x) + scale*(e-x) is convex in x on each
    # subinterval. Also bound e-x by the maximum random support.
    volume = (1./r + scale*(b[i]-x)).max(0)
    weak = 1./r.min(0) + scale*b[i]*upper[i]
    high = np.maximum.reduceat(np.minimum(volume, weak), start)
    floor = np.r_[np.interp(0., h, rho), 1./high]
    return top, np.minimum.accumulate(floor)


def _clock(e, k, d, beta, pivot, early, late, light, integral):
    """Lower bound on tau / (incident energy per mass × wind density)."""
    end = np.searchsorted(e, d) + 1
    x, I = e[:end], integral[:end]
    # Convex energy bounds the slope from below at each new maximum.
    length = 1.-early
    slope = np.where(x <= pivot, x/late-k*late, (x-pivot)/length-k*length)
    slope = np.maximum(np.maximum(slope, x-k), 0.)
    demand = slope**2 + 4.*k*x - beta**2
    if np.any((I == 0.) & (demand > 0.)) or light.max() == 0.:
        return np.inf
    t = np.divide(demand, I, out=np.zeros_like(x), where=I > 0.)
    return max(np.max(t), 2.*(1.-beta)/light.max())


def _passage(e, k, d, beta, pivot, early, late, t, integral):
    """Allow enough time to reach the pivot, then the wind."""
    speed = np.sqrt(np.maximum(0., beta**2-4.*k*e) + t*integral)
    denom = speed[1:]+speed[:-1]
    travel = np.divide(2.*np.diff(e), denom, out=np.ones_like(denom), where=denom > 0.)
    n, m = np.searchsorted(e, [pivot, d])
    before, after = travel[:n].sum(), travel[n:m].sum()
    factor = max(1., before/late, after/(1.-early), before+after)
    return t*factor**2, np.minimum(1., np.r_[0., travel.cumsum()]/factor)


def _weights(left, right):
    """Integrate (1-Y)² and Y(1-Y) even over a short interval."""
    length = right-left
    mid = .5*(left+right)
    rest = .5*((1.-left)+(1.-right))
    var = length**2/12.
    return length*np.array([rest**2+var, mid*rest-var])


def _mass(e, rho, k, pivot, early, late, first):
    """Lower bounds on the two density integrals with cold and wind weights."""
    # Two chords meeting at the last crossing bound the energy from above.
    slope = min(1., max(k*early+pivot/early, k*late+pivot/late))
    a = 1.-slope
    b = max(0., (early*(1.-k*early)-pivot)/(1.-early))
    join = b/(a+b) if a+b > 0. else .5

    def below(l, u, slope, offset):
        left, right = _roots(e+offset, k, slope)
        right = np.clip(right, l, u)
        left = np.clip(np.maximum(left, first), l, right)
        return _weights(l, left) + _weights(right, u)

    # Count the region below each threshold and the first approach only once.
    weights = below(0., join, slope, 0.) + below(join, 1., 1.+b, b)
    return rho[-1]*_weights(0., 1.) - weights[:, :-1] @ np.diff(rho)


def budgets(h, rho, light, quench, *, cold, hot, slip, pressure, strength,
            marker, beta, pivot, refine):
    """Minimum volume, resident mass and wind mass per unit rate of uptake.

    Use the enthalpy and volumetric losses of the undriven pressure table.
    'quench' bounds losses that need not decrease like density squared.
    Allow the shear support anywhere within 'strength' at each point.
    """
    if not (0. < pivot < 1. and np.shape(strength) == (2,)
            and 0. <= strength[0] <= strength[1] <= 1.):
        raise ValueError("Check pivot and strength of pressure support")
    if not isinstance(refine, (int, np.integer)) or refine < 1:
        raise ValueError("Choose a positive integer refinement")
    energy = hot-cold + .5*slip**2
    k, d = .5*slip**2/energy, (hot-cold)/energy
    end = max(d, .25/k) if k > .5 else d
    h = (h-cold)/energy
    if not (h[0] <= 0. < d and h[-1]*(1.+1.e-14) >= end):
        raise ValueError("Extend the table over both donors and the maximum shear heating")
    pivot = min(pivot, .8*d)
    points = np.geomspace(end*1.e-9, end, 384*refine+1)
    e = np.unique(np.r_[0., points, pivot, d, h[(h > 0.) & (h < end)]])

    scale = energy/(2.5*pressure)
    first, _ = _roots(pivot, k)
    windows = np.linspace(first, 1., 16*refine+1)
    least = np.full(3, np.inf)
    for early, late in zip(windows[:-1], windows[1:]):
        # With zero minimum support these envelopes do not depend on 'late'.
        if early == first or strength[0] > 0.:
            top, density = _bounds(e, k, h, rho, light, quench, scale, strength, pivot, late)
            integral = np.r_[0., (2.*np.diff(e)*top).cumsum()]
        t = _clock(e, k, d, beta, pivot, early, late, top, integral)
        if np.isinf(t):
            continue
        t, arrived = _passage(e, k, d, beta, pivot, early, late, t, integral)
        a, b = _mass(e, density, k, pivot, early, late, arrived)
        least = np.minimum(least, t*np.array([.5, (1.-marker)*a, b+marker*a]))
    if not np.isfinite(least).all():
        raise ValueError("The supported layer cannot cross the gap in cooling")
    return energy*least
