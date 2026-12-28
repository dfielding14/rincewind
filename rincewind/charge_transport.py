"""Velocity fluctuations needed to transport several reacting elements.

See docs/layer-reactions.md for assumptions and a shear layer example.
"""

from math import fsum

import numpy as np


def _tails(p, m, total):
    """Mass and first moment above each positive conditional velocity."""
    i = np.flatnonzero(m > 0.)
    i = i[np.argsort(m[i]/p[i])[::-1]]
    mass, moment = np.cumsum(p[i]), np.cumsum(m[i])
    if i.size:
        moment[-1] = total   # identical endpoint for the two signs
    return zip(mass.tolist(), moment.tolist())


def _envelope(tails):
    """Walk the increasing part of the upper concave hull of the tails."""
    hull = [(0., 0.)]
    for mass, moment in sorted(tails):
        if moment <= hull[-1][1]:
            continue
        while len(hull) > 1:
            a, x = hull[-2]
            b, y = hull[-1]
            if mass > b and (moment-y)/(mass-b) < (y-x)/(b-a):
                break
            hull.pop()      # the new tail gives a larger slope
        hull.append((mass, moment))
    for (a, x), (b, y) in zip(hull, hull[1:]):
        yield b-a, (y-x)/(b-a)


def velocity_law(partitions):
    """Least-variance common velocity, returned as probabilities and speeds.

    Each pair (p, m) describes mutually exclusive labels, e.g. the charges
    of one element. p gives probabilities and m their covariances with a
    single velocity fluctuation. Its mean conditional on label i is m[i]/p[i].
    Dependence between different sets of labels is unrestricted.
    """
    positive, negative = [], []
    for p, m in partitions:
        p, m = np.asarray(p, float), np.asarray(m, float)
        if p.ndim != 1 or m.shape != p.shape:
            raise ValueError("Supply one probability and covariance per label")
        if (not np.isfinite(p).all() or not np.isfinite(m).all()
                or np.any(p < 0.) or abs(fsum(p)-1.) > 1.e-12):
            raise ValueError("Need finite values and probabilities summing to one")
        if np.any((p == 0.) & (m != 0.)):
            raise ValueError("An absent state cannot carry a flux")
        total = .5*fsum(abs(m))
        if abs(fsum(m)) > 1.e-12*total:
            raise ValueError("The covariances of a partition must sum to zero")
        positive.extend(_tails(p, m, total))
        negative.extend(_tails(p, -m, total))

    law = list(_envelope(positive))
    law.extend((p, -v) for p, v in _envelope(negative))
    rest = 1.-fsum(p for p, v in law)
    if rest < -1.e-12:
        raise ArithmeticError("Inconsistent positive and negative tails")
    if rest > 0.:
        law.append((rest, 0.))
    return tuple(np.asarray(law).T)


def minimum_variance(partitions):
    """Least variance for the simultaneous fluxes given to velocity_law."""
    p, v = velocity_law(partitions)
    return float((p*v) @ v)


def layer_rms(y, abundances, speed):
    """Return interval midpoints and the minimum normal rms at each midpoint.

    Supply one (nodes, states) array per element, each with constant total
    abundance. speed is the local inward mass flux divided by density,
    a scalar or one value per interval. Use linear interpolation as in
    shear.react. Coincident nodes with equal populations add no interval.
    """
    y = np.asarray(y, float)
    if y.ndim != 1 or y.size < 2 or not (0. <= y[0] < y[-1] <= 1.):
        raise ValueError("Supply increasing layer coordinates between zero and one")
    dy = np.diff(y)
    speed = np.broadcast_to(np.asarray(speed, float), dy.shape)
    if not (np.all(dy >= 0.) and np.all(speed >= 0.) and np.isfinite(speed).all()):
        raise ValueError("Need ordered nodes and finite nonnegative speeds")

    use = dy > 0.
    mid = ((y[1:]+y[:-1])*.5)[use]
    scale = speed[use]*(1.-mid)/dy[use]
    groups = []
    for x in abundances:
        x = np.asarray(x, float)
        if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all() or np.any(x < 0.):
            raise ValueError("Supply nonnegative abundances at each node")
        total = x.sum(1)
        if total[0] <= 0. or not np.allclose(total, total[0], rtol=1.e-10, atol=0.):
            raise ValueError("Each partition must have constant positive total")
        x = x/total[:, None]
        delta = np.diff(x, axis=0)
        if np.any(delta[~use]):
            raise ValueError("Abundance jumps at coincident nodes")
        p = ((x[1:]+x[:-1])*.5)[use]
        m = scale[:, None]*delta[use]
        # Restore zero sum even when a rare state's change is smaller than
        # one rounding unit of the most abundant state.
        m -= p*m.sum(axis=1, keepdims=True)
        groups.append(zip(p, m))
    if not groups:
        raise ValueError("Supply at least one element")
    return mid, np.sqrt([minimum_variance(node) for node in zip(*groups)])


def flux_limit(pressure, theta, demand, *, random_enthalpy=None, slip=0., correlation=1.):
    """Upper bound on inward mass flux per area through a steady layer.

    Supply total normal pressure, thermal P/rho and the dimensionless
    rms from layer_rms(..., speed=1.). Optionally limit the random
    specific enthalpy. Then slip is the remaining tangential speed
    difference from the wind. Allow arbitrary directional variances.
    See docs/layer-reactions.md for what is held fixed.
    """
    p, t, r, u = (np.asarray(x, float) for x in (pressure, theta, demand, slip))
    if (not all(np.isfinite(x).all() for x in (p, t, r, u)) or
            np.any(p <= 0.) or np.any(t <= 0.) or np.any(r < 0.) or
            not 0. < correlation <= 1.):
        raise ValueError("Check pressure, thermal pressure per mass, demand and shear")
    scale = p/np.sqrt(t)
    if random_enthalpy is None:
        return np.where(r > 0., .5*scale/np.where(r > 0., r, 1.), np.inf)

    energy = np.asarray(random_enthalpy, float)
    if not np.isfinite(energy).all() or np.any(energy < 0.):
        raise ValueError("Supply a nonnegative random enthalpy per mass")
    b = 2.*energy/t
    w = np.abs(u)/(correlation*np.sqrt(t))

    # x is normal velocity variance in units of thermal P/rho.
    # The shear-only maximum is at peak, the ionic maximum at x=1.
    peak = b/(6.+b)
    safe = np.where(r > 0., r, 1.)
    across = (b-np.minimum(w/safe, np.sqrt(b))**2)/3.
    x = np.maximum(peak, np.minimum(1., across))
    ions = np.sqrt(x)/(1.+x)/safe
    shear = b/(2.*np.sqrt(3.+b))/np.where(w > 0., w, 1.)
    rate = np.where((r > 0.) & (across >= peak), ions, shear)
    return np.where((r == 0.) & (w == 0.), np.inf, scale*rate)
