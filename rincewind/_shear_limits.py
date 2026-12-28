"""Lower bounds on steady layer times and inventories. See docs/layer-limits.md."""

import numpy as np


def _travel(curve):
    """Bounds on the time ratio and on integrals from both ends of the path."""
    stop = curve.hot + 1
    e, q, I = curve.x[:stop], curve.rate[:stop], curve.area[:stop]
    de = np.diff(e)
    # Two lower bounds on the integral of 1/sqrt(I) across each interval.
    upper = I[:-1] + de*np.maximum(q[1:], q[:-1])
    linear = 2.*de/(np.sqrt(I[:-1]) + np.sqrt(upper))
    mean = de/np.sqrt(I[:-1] + de*(2.*q[:-1]+q[1:])/6.)
    B = np.maximum(linear, mean)

    # An insulated profile must pass every barrier between the two feeds.
    # The interval boundaries already include the extrema of 4 k e / I.
    minimum = np.minimum(curve.threshold[:stop-1], curve.threshold[1:stop])
    passage = B.sum()**2 + B @ minimum / B.sum()
    k = curve.k
    flux = 1. if k <= .5 else 4.*k*(1.-k)
    eta = max(flux, curve.lower, passage)
    left = np.r_[0., B.cumsum()]/np.sqrt(eta)
    right = np.r_[B[::-1].cumsum()[::-1], 0.]/np.sqrt(eta)

    if k <= .5 or eta > curve.threshold[curve.hot:].max()*(1.+1.e-10):
        # No turn is possible. Upper-bound the remaining distance in Y
        # to the wind using a lower chord of the squared gradient.
        gradient2 = I*(eta - curve.threshold[:stop])
        shift = eta*de*np.maximum(np.diff(q), 0.)/8.
        a, b = gradient2[:-1]-shift, gradient2[1:]-shift
        total = np.sqrt(np.maximum(a, 0.)) + np.sqrt(np.maximum(b, 0.))
        use = (a >= 0.) & (b >= 0.) & (total > 0.)
        width = np.divide(2.*de, total, out=np.full_like(de, np.inf), where=use)
        left = np.maximum(left, 1.-np.r_[width[::-1].cumsum()[::-1], 0.])
    return eta, left, right


def _weights(y):
    """Primitive weights for volume, cloud material and wind material."""
    return np.array([y*(1.-y/2.), y*(1.-y+y*y/3.), y*y*(.5-y/3.)])


def budgets(curve, density, g):
    """Bound eta times each inventory using the tabulated relative density."""
    eta, left, right = _travel(curve)
    e, k = curve.x, curve.k
    # The convex total enthalpy implies e(Y) <= Y - k Y². Its two
    # roots enclose all gas that can be above a given enthalpy.
    root = np.sqrt(np.maximum(1.-4.*k*e, 0.))
    first = 2.*e/(1.+root)
    path = np.pad(left, (0, len(e)-len(left)), mode="edge")
    measure = _weights(np.maximum(first, path))
    full = _weights(1.)
    if k > .5:
        second = np.minimum(1., (1.+root)/(2.*k))
        sides = _weights(first) + full[:, None] - _weights(second)
        measure = np.maximum(measure, sides)
    measure[:, -1] = full

    # Accumulate the lower envelopes of the three integrands from both
    # ends. Summation by parts counts the global minimum only once.
    values = np.array([g, density*g, density*g])
    low = np.minimum.accumulate(values, axis=1)
    budget = low[:, -1]*full - np.sum(np.diff(low)*measure[:, :-1], axis=1)
    high = np.minimum.accumulate(values[:, ::-1], axis=1)[:, ::-1]
    y = right[1:]
    tail = np.array([.5*y*y, np.zeros_like(y), y*y*(.5-y/3.)])
    budget += np.sum(np.diff(high[:, :len(right)])*tail, axis=1)
    return eta, budget


def light_error(curve):
    """Minimum error in the thin cumulative light below any sampled knot."""
    e = curve.x[:curve.hot+1]
    k = curve.k
    required = np.where(e < k, 2.*np.sqrt(k*e), k+e)
    predicted = np.sqrt(curve.area[:curve.hot+1])
    return np.max(required-predicted)
