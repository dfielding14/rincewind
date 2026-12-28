"""Lower bounds on steady layer times and inventories. See docs/layer-limits.md."""

import numpy as np


def _integrals(de, q, I, offset):
    """Integrate 1/sqrt(I + offset) in each bin with linear q=I' and offset."""
    speed = np.sqrt(I + offset)
    a, b = speed[:-1], speed[1:]
    bend = .5*de*np.diff(q)
    z = np.sqrt(abs(bend))/(a+b)
    B = 2.*de/(a+b)
    down, up = bend < 0., bend > 0.
    B[down] *= np.arctan(z[down])/z[down]
    # atanh(z) = asinh(z / sqrt(1-z²)). Evaluate (a+b)²-bend
    # as a sum of positive terms, even next to a gap in cooling.
    delta = 2.*(I[:-1] + a*b) + de*q[:-1] + offset[:-1] + offset[1:]
    B[up] *= np.arcsinh(np.sqrt(bend[up])/np.sqrt(delta[up]))/z[up]
    return B


def _conducting(curve, beta, eta):
    """Bound time and first passage when heat crosses the cold edge."""
    stop = curve.hot + 1
    e, q, I = curve.x[:stop], curve.rate[:stop], curve.area[:stop]
    de = np.diff(e)
    lo, hi = curve.threshold[:stop-1], curve.threshold[1:stop]
    minimum, maximum = np.minimum(lo, hi), np.maximum(lo, hi)

    # A loss-free initial gap has a fixed duration, independent of eta.
    n = np.searchsorted(I, 0., side="right") - 1
    gap = 2.*e[n]/(beta + np.sqrt(curve.excess[n])) if n else 0.
    if gap >= 1.:
        raise ValueError("The cooling gap spans the entire layer")

    # Bound both moments of the loss using upper limits on the first
    # crossing of each knot. Include possible excursions past the wind.
    cap = np.maximum.accumulate(curve.rate[::-1])[::-1][:stop]
    drop = -np.diff(cap)
    eta = max(eta, 4.*(1.-beta)/cap[0])
    for _ in range(2):
        base = eta
        B = _integrals(de, q, I, curve.excess[:stop]/base)
        # Near a stall the passage can be arbitrarily long.
        width = np.divide(B, np.sqrt(base-maximum), out=np.full_like(B, np.inf),
                          where=base > maximum*(1.+1.e-10))
        y = np.minimum(1., width.cumsum())
        power = 4.*(1.-beta)/(cap[-1] + drop @ (y*(2.-y)))
        moment = .25*(cap[-1] + drop @ (y*y))
        flux = (1.-beta)*(1.+beta)/(1. + 2.*max(2.*curve.k-1., 0.)*moment)
        active = B[n:]
        passage = (active.sum()/(1.-gap))**2 + active @ minimum[n:] / active.sum()
        eta = max(base, power, flux, passage)
        if eta == base:
            break
    if n:
        B[:n] *= np.sqrt(eta/base)
    return eta, B, width


def _travel(curve, beta):
    """Bounds on the time ratio and on integrals from both ends of the path."""
    stop = curve.hot + 1
    e, q, I = curve.x[:stop], curve.rate[:stop], curve.area[:stop]
    de = np.diff(e)
    k = curve.k
    flux = (1.-beta)*(1.+beta) if k <= .5 else 4.*k*(1.-k) - beta**2
    eta = max(flux, curve.lower)
    if beta:
        eta, B, width = _conducting(curve, beta, eta)
    else:
        # Two lower bounds on the integral of 1/sqrt(I) in each bin.
        upper = I[:-1] + de*np.maximum(q[1:], q[:-1])
        linear = 2.*de/(np.sqrt(I[:-1]) + np.sqrt(upper))
        mean = de/np.sqrt(I[:-1] + de*(2.*q[:-1]+q[1:])/6.)
        B = np.maximum(linear, mean)
        minimum = np.minimum(curve.threshold[:stop-1], curve.threshold[1:stop])
        eta = max(eta, B.sum()**2 + B @ minimum / B.sum())
        width = np.inf
    left = np.r_[0., B.cumsum()]/np.sqrt(eta)
    right = np.r_[B[::-1].cumsum()[::-1], 0.]/np.sqrt(eta)

    if k <= .5 or eta > curve.threshold[curve.hot:].max()*(1.+1.e-10):
        # No turn is possible. Upper-bound the remaining distance in Y
        # to the wind using a lower chord of the squared gradient.
        gradient2 = I*(eta - curve.threshold[:stop]) + curve.excess[:stop]
        shift = eta*de*np.maximum(np.diff(q), 0.)/8.
        a, b = gradient2[:-1]-shift, gradient2[1:]-shift
        total = np.sqrt(np.maximum(a, 0.)) + np.sqrt(np.maximum(b, 0.))
        use = (a >= 0.) & (b >= 0.) & (total > 0.)
        chord = np.divide(2.*de, total, out=np.full_like(de, np.inf), where=use)
        width = np.minimum(width, chord)
        left = np.maximum(left, 1.-np.r_[width[::-1].cumsum()[::-1], 0.])
    return eta, left, right, width


def _weights(y):
    """Primitive weights for volume, cloud material and wind material."""
    return np.array([y*(1.-y/2.), y*(1.-y+y*y/3.), y*y*(.5-y/3.)])


def budgets(curve, density, g, beta=0.):
    """Bound eta times each inventory using the tabulated relative density."""
    eta, left, right, width = _travel(curve, beta)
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
    if beta:
        # After first passage, the rest of the path stays above each
        # threshold below the wind enthalpy, even if the layer turns.
        y = np.maximum(0., 1.-width.cumsum())
        tail = np.maximum(tail, [.5*y*y, y**3/3., y*y*(.5-y/3.)])
        # The tangent at the cloud gives e(Y) >= beta Y - k Y².
        # Between its two roots the path must be above the threshold.
        root = np.sqrt(np.maximum(beta**2 - 4.*k*e[1:], 0.))
        cold = 2.*e[1:]/np.maximum(beta+root, 2.*e[1:])
        warm = (beta+root)/np.maximum(beta+root, 2.*k)
        sides = _weights(warm) - _weights(cold)
        tail = np.maximum(sides, np.pad(tail, ((0, 0), (0, len(e)-len(right)))))
    budget += np.sum(np.diff(high[:, :tail.shape[1]+1])*tail, axis=1)
    return eta, budget


def light_error(curve, beta=0., eta=0.):
    """Minimum error in the thin cumulative light below any sampled knot."""
    e = curve.x[:curve.hot+1]
    k = curve.k
    required = np.where(e < k, 2.*np.sqrt(k*e), k+e)
    I = curve.area[:curve.hot+1]
    if beta:
        # The first crossing is rising. Combine its minimum slope with
        # convexity of the total enthalpy (see docs/layer-limits.md).
        required = np.maximum(required, np.minimum(k+e, np.sqrt(beta**2 + eta*I)))
    predicted = np.sqrt(beta**2 + (1.-beta)*(1.+beta)*I)
    return np.maximum(0., np.max(required-predicted))
