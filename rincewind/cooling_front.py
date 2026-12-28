"""Rate of entrainment and spectrum of a thin radiating layer."""

import jax.numpy as jnp

from .clouds import TEMPERATURE_RTOL
from .physics import GAMMA

CP = GAMMA/(GAMMA-1.)


def rate(cold, hot, slip, pressure, cooling, exponent=1.):
    """Inverse front time with T=P/rho and the solver's power-law table.

    Integrate CP * P * Lambda(T) * (T_hot/T)**(2-p) d ln T.
    This integral determines the inward flux of energy. The wind supplies
    CP * (T_hot - T_cold) + slip²/2 per gram. See docs/thin-front.md.
    """
    cold, hot, slip, pressure = jnp.broadcast_arrays(cold, hot, slip, pressure)
    if cooling is None:
        return jnp.zeros_like(cold)
    knots = jnp.asarray(cooling.T[:-1])
    upper = jnp.append(knots[1:], jnp.inf)  # Extend the last slope.
    lo = jnp.maximum(knots, cold[..., None])
    hi = jnp.maximum(lo, jnp.minimum(upper, hot[..., None]))
    slope = jnp.asarray(cooling.slope)
    a = slope + exponent - 2.
    width = jnp.log1p((hi-lo)/lo)
    # Evaluate at the larger end of the integrand, even on a steep segment.
    edge = jnp.where(hi > lo, jnp.where(a > 0., hi, lo), knots)
    height = jnp.asarray(cooling.rate[:-1])*(edge/knots)**slope
    height *= (hot[..., None]/edge)**(2.-exponent)
    integral = -jnp.expm1(-jnp.abs(a)*width)/jnp.where(a == 0., 1., jnp.abs(a))
    integral = CP*pressure*jnp.sum(height*jnp.where(a == 0., width, integral), -1)
    supported = (cold >= cooling.cutoff*(1.-TEMPERATURE_RTOL)) & (hot > cold)
    drop = CP*(hot-cold)+.5*slip**2
    return jnp.where(supported, 2.*integral/jnp.where(drop > 0., drop, 1.)**2, 0.)


def tabulated(h, density, loss, cold, hot, slip, exponent=1., to_cloud=0.,
              *, drive=None):
    """Inverse front time and fractions of its light at each enthalpy knot.

    Supply loss per volume, including any density dependence. Take
    density and weighted loss to be linear in h. Within each interval
    interpolate photon yields linearly in cumulative weighted loss.
    The last axis of each table spans the cooling curve. A fraction
    to_cloud in [0, 1) of the incident heat crosses the cold edge.
    Normalize photon yields to the energy actually radiated.
    For a driven front, supply the pressure strength and correct loss
    for the density and enthalpy changes in the bright layer.
    """
    h, density, loss = jnp.broadcast_arrays(h, density, loss)
    a, b = h[..., :-1], h[..., 1:]
    span = jnp.where(b > a, b-a, 1.)
    high, low = jnp.asarray(hot)[..., None], jnp.asarray(cold)[..., None]
    u, v = (jnp.clip((x-a)/span, 0., 1.) for x in (low, high))
    rho = (1.-v)*density[..., :-1]+v*density[..., 1:]
    rho_h = jnp.sum(jnp.where((a < high) & (high <= b), rho, 0.), -1)
    good = (hot > cold) & (cold >= h[..., 0]) & (hot <= h[..., -1])
    good &= (rho_h > 0.) & jnp.all((density > 0.) & (loss >= 0.), -1)
    good &= jnp.all(b > a, -1)

    ref = jnp.where(good, rho_h, 1.)[..., None]
    weighted = (density/ref)**(1.-exponent) * loss/ref
    left, right = weighted[..., :-1], weighted[..., 1:]
    middle = .5*(u+v)
    width = jnp.maximum(0., jnp.minimum(b, high)-jnp.maximum(a, low))
    dI = jnp.where(good[..., None], width*((1.-middle)*left+middle*right), 0.)
    drop = jnp.where(good, hot-cold + .5*slip**2, 1.)
    span = (1.-to_cloud)*(1.+to_cloud)
    inv_time = (2.*dI.sum(-1)/drop**2)/span

    # Heat flux squared increases by dI. Take small differences of
    # roots as ratios, even if most heat reaches the cloud.
    cumulative = jnp.cumsum(dI, axis=-1)
    if drive is not None:
        # The layer must cross every enthalpy knot. Otherwise shear
        # heating turns it back before it reaches the radiating gas.
        thermal = 1.-jnp.asarray(drive)
        rise = jnp.clip((b-low)/thermal[..., None], 0., high-low)
        slip2 = jnp.asarray(slip)**2
        barrier = slip2[..., None]*rise - .5*(to_cloud*drop[..., None])**2
        rate = cumulative/jnp.where(barrier > 0., barrier, 1.)
        inv_time = jnp.minimum(inv_time, jnp.min(jnp.where(barrier > 0., rate, jnp.inf), -1))
        # At an insulated surface the limiting ratio is a derivative.
        surface = jnp.sum(jnp.where((a <= low) & (low < b), (1.-u)*left+u*right, 0.), -1)
        bound = thermal*surface/jnp.where(slip2 > 0., slip2, 1.)
        insulated = (to_cloud == 0.) & (slip2 > 0.)
        inv_time = jnp.where(insulated, jnp.minimum(inv_time, bound), inv_time)
    base = (to_cloud**2/span)*cumulative[..., -1:]
    end = jnp.sqrt(cumulative+base)
    zero = jnp.zeros_like(end[..., :1])
    start = jnp.concatenate((jnp.sqrt(base), end[..., :-1]), -1)
    norm = jnp.where(end > 0., end+start, 1.)
    radiation = end[..., -1:]*(1.-to_cloud)
    light = dI/norm/jnp.where(radiation > 0., radiation, 1.)

    def coordinate(x):
        full = jnp.where(left+right > 0., left+right, 1.)
        return x*((2.-x)*left+x*right)/full

    # Mean fractional integral between the two clipped edges under dQ.
    t = (end+2.*start)/(3.*norm)
    w = (1.-t)*coordinate(u)+t*coordinate(v)
    w = jnp.where(left == 0., 1., jnp.where(right == 0., 0., w))
    w = jnp.where(light > 0., jnp.clip(w, 0., 1.), 0.)
    photons = (jnp.concatenate((light*(1.-w), zero), -1) +
               jnp.concatenate((zero, light*w), -1))
    return inv_time, photons
