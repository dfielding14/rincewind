"""Eddy response to a change of occupied volume. See docs/porosity.md."""

import jax.numpy as jnp

from .. import cascade, flux_memory
from ..physics import GAMMA
from . import occupied

BETA = (GAMMA-1.)/GAMMA


def advect(z, mass, stage, final, F, G):
    """Advect the reciprocal opening with the two wind mass transfers F, G."""
    def change(value, moved):
        q = moved[1:-1]
        jump = jnp.diff(value)
        return -jnp.r_[0., jnp.maximum(q, 0.)*jump]-jnp.r_[jnp.minimum(q, 0.)*jump, 0.]

    # M / alpha is constant per unit volume at a contact in a uniform
    # wind. Flux differences in excess of the local value let injected
    # mass copy that value. Use expm1 for accuracy in a dilute wind.
    inverse = jnp.expm1(-z)
    first = change(inverse, F)/stage
    mixed = inverse+.5*((2.*final-mass)*first+change(inverse+first, G))/final
    return -jnp.log1p(mixed)


def floor(alpha, c2, s2, delayed):
    """A sufficient delay to damp pressure and heat waves at zero slip.

    c2 and s2 are the common-pressure sound speed and radial eddy speed
    squared, in units of the squared intrinsic wind sound speed. The
    bound assumes pressure balance and zero imposed turbulent flux.
    """
    fast = .5*(c2+s2+jnp.sqrt((c2-s2)**2+4.*BETA*alpha*s2))
    limit = c2-1.+fast*jnp.maximum((1.-BETA)/(c2-BETA*alpha)-1., 0.)
    if delayed:
        frozen = c2/alpha
        upper = .5*(frozen+s2+jnp.sqrt((frozen-s2)**2+4.*BETA*s2))
        limit = jnp.maximum(limit, (frozen-1.)*(1.-s2/upper))
    return limit


def lag(rule, g, hot, E, C, V, k):
    """Limit porosity response using the actual volumes in each shell."""
    opening = hot.volume/g.volume
    pressure = (GAMMA-1.)*occupied._thermal(hot, E)/hot.volume
    volume = BETA*occupied.enthalpy(g, C)/pressure if V is None else V.sum(-1)
    rho = E[:, 0]/hot.volume
    contrast = rho*volume/jnp.where(C[..., 0] > 0., C[..., 0], 1.)
    c2 = opening+(contrast*volume).sum(0)/g.volume
    s2 = BETA*k*rho/pressure
    return jnp.maximum(rule.porosity_lag, floor(opening, c2, s2, V is not None))


def relax(mixing, lag, z, fraction, k, length, dt):
    """Relax log porosity over a multiple of the eddy response time."""
    distance = dt*jnp.sqrt(2.*k)
    path = 3.*lag*mixing*length
    weight = -jnp.expm1(-distance/jnp.where(path > 0., path, 1.))
    weight = jnp.where((path > 0.) & (k > 0.), weight, 1.)
    return z+weight*(jnp.log(fraction)-z)


def profile(model, g, hot, E, extra):
    """Return powers, the admissible current and the eddies' open fraction."""
    offset = jnp.log(hot.volume/g.volume)-extra.log_open
    faces = occupied.open_area(g, hot)
    out = flux_memory.powers(model.turbulence, faces, E, extra.KL, extra.J, offset=offset)
    k = cascade.energy(extra.KL)/E[:, 0]
    out["transport_lag_ratio"] = lag(model.displacement, g, hot, E, extra.cold, extra.cloud_V, k)
    out["transport_open_fraction"] = jnp.exp(extra.log_open)
    return out
