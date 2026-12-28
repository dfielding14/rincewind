"""Bound the depth of a radiating layer without choosing a steady branch."""

import numpy as np


def _time(xp, a, b, left, right, increment, k, beta):
    """Upper bound on dimensionless front time. See docs/layer-depth.md."""
    # x runs from 0 to 1-k. J is the cumulative integral of the loss,
    # normalized to 1 at the wind. On each interval use a linear lower
    # bound (tangent or chord) with values left and right.
    def maximum(numerator, bound=None):
        # On the left the previous interval already gives an equal or
        # stronger limit when the numerator is positive.
        positive = xp.maximum(numerator, 0.)
        y = positive/xp.where(right > 0., right, 1.)
        y = xp.where((positive > 0.) & (right == 0.), xp.inf, y)
        return xp.max(y if bound is None else xp.minimum(y, bound), axis=-1)

    # The squared gradient equals eta J + beta² - 4 k x.
    # B makes it nonnegative everywhere. It can be negative at low slip.
    cold = beta**2-4.*k[..., None]*a
    hot = beta**2-4.*k[..., None]*b
    B = xp.where(hot[..., -1] > 0., -hot[..., -1], maximum(-hot))
    turn = (1.-beta)*(1.+beta)
    Q = xp.minimum(maximum(4.*b-beta**2), 4.*(1.-beta)*maximum(b))
    if beta > 0.:
        # Reach d using heat supplied at the boundary alone. This
        # construction also covers a dark interval by the cold edge.
        dark = xp.max(xp.where(left == 0., a, 0.), axis=-1)
        start = 2.*dark/(beta+xp.sqrt(xp.maximum(0., beta**2-4.*k*dark)))
        stop = beta/xp.maximum(beta, 2.*k)
        y = xp.where((start > 0.) & (start < stop), (2.*start+stop)/3., xp.minimum(.2, stop))
        d = (y*(beta-k*y))[..., None]
        # Inside a bin J increases at least quadratically in the
        # distance from a. This remains useful at zero left loss.
        denominator = 4.*(d-a)*increment
        ramp = (b-a)**2/xp.where(denominator > 0., denominator, 1.)
        ramp = xp.where(denominator > 0., ramp, xp.inf)
        after = 4.*(1.-beta)*maximum(b-d, ramp)/xp.where(y < 1., 1.-y, 1.)**2
        Q = xp.minimum(Q, xp.where(y < 1., after, xp.inf))
    Q = xp.maximum(Q, turn)

    # The time to cross this envelope is concave in (eta-B)^(-1/2).
    # One tangent gives a sharper bound than the quadratic trial Q.
    regular = xp.isfinite(Q) & xp.isfinite(B)
    bottom = xp.where(regular, B, 0.)
    top = xp.where(regular, Q, turn)
    low = xp.maximum(turn, xp.maximum(bottom, .1*top))
    # Start near the thin estimate if the losses concentrate at the
    # cold end. For uniform loss the quadratic trial itself is exact.
    mean = xp.sum((a+b)*increment, axis=-1)
    weight = xp.minimum(1., mean/xp.where(b[..., -1] > 0., b[..., -1], 1.))
    T = low + xp.maximum(weight*(top-low), 1.e-8*low)
    u = xp.sqrt(xp.maximum(0., T[..., None]*left+cold))
    v = xp.sqrt(xp.maximum(0., T[..., None]*right+hot))
    speed = xp.where(u+v > 0., u+v, 1.)
    passage = 2.*(b-a)/speed
    # Cooling confined to a short interval near the hot edge can
    # make the tangent almost horizontal. Round its intercept up.
    margin = 32.*xp.finfo(T.dtype).eps
    G = passage.sum(axis=-1)+margin
    slope = left/xp.where(u > 0., u, 1.) + right/xp.where(v > 0., v, 1.)
    D = (T-bottom)*(passage*slope/speed).sum(axis=-1)
    usable = regular & (D+1. > G) & xp.all((b == a) | (u+v > 0.), axis=-1)
    ratio = D/xp.where(usable, D+1.-G, 1.)
    # Almost all the power can reach the cloud. The desired time then
    # approaches zero and the negative offset B can cancel the tangent.
    refined = bottom+(T-bottom)*ratio**2 + margin*(1.+T)
    return xp.where(usable, xp.maximum(turn, xp.minimum(Q, refined)), Q)


def capacity(energy, loss, cold, hot, slip, beta=0., *, xp=np):
    """Sufficient mass flux per area per unit maximum depth [g/cm³/s].

    energy is specific enthalpy, including any random pressure support,
    and loss is nonnegative radiated power per volume. Both use the last
    axis for thermal knots. The bound assumes linear interpolation of
    loss and a common diffusivity proportional to inverse density.
    beta is the fraction of incident energy reaching the cloud.
    Zero means the table cannot certify a positive rate.
    """
    if not 0. <= beta < 1.:
        raise ValueError("The fraction reaching the cloud must be in [0, 1)")
    h, power = xp.broadcast_arrays(xp.asarray(energy), xp.asarray(loss))
    if h.ndim == 0 or h.shape[-1] < 2:
        raise ValueError("Supply at least two enthalpy knots")
    cold, hot, slip = map(xp.asarray, (cold, hot, slip))
    span = xp.diff(h, axis=-1)
    ok = (cold >= h[..., 0]) & (hot <= h[..., -1]) & (hot > cold)
    ok &= xp.all((span > 0.) & xp.isfinite(span), axis=-1)
    ok &= xp.all((power >= 0.) & xp.isfinite(power), axis=-1)
    A = xp.where(ok, hot-cold+.5*slip**2, 1.)
    k = .5*slip**2/A
    knots = xp.clip(h, cold[..., None], hot[..., None])
    x = (knots-cold[..., None])/A[..., None]
    dh = xp.where(span > 0., span, 1.)
    def interpolate(edge):
        t = xp.clip((edge-h[..., :-1])/dh, 0., 1.)
        return (1.-t)*power[..., :-1]+t*power[..., 1:]

    first = interpolate(knots[..., :-1])
    last = interpolate(knots[..., 1:])
    dx = xp.diff(x, axis=-1)
    pieces = dx*(first+last)
    integral = xp.cumsum(pieces, axis=-1)
    total = integral[..., -1]
    unit = xp.where(total > 0., total, 1.)[..., None]
    zero = xp.zeros_like(pieces[..., :1])
    left = xp.concatenate((zero, integral[..., :-1]), axis=-1)/unit
    right = left+dx*xp.minimum(2.*first, first+last)/unit
    eta = _time(xp, x[..., :-1], x[..., 1:], left, right, pieces/unit, k, beta)
    rate = 2.*total/(A*eta)
    return xp.where(ok & xp.isfinite(rate) & (rate > 0.), rate, 0.)
