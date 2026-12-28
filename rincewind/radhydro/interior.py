"""Two-way mixing between layers of a cloud. See docs/cloud-interior.md."""

import jax
import jax.numpy as jnp

from ..physics import GAMMA
from . import matter


def connections(left, right, width, length, capacity, *, sphere=None):
    """Equal rates for both directions along exponentially distributed paths.

    Lengths have common units. Capacity at each internal face bounds *all*
    paths crossing it, including ones that start several layers away.
    """
    n = left.shape[-1]
    upper = jnp.arange(n)[:, None] < jnp.arange(n)[None, :]
    face = jnp.concatenate((jnp.zeros_like(left[..., :1]), capacity), axis=-1)
    allowed = jnp.where(upper, face[..., None, :], jnp.inf)
    smallest = jax.lax.cummin(allowed, axis=allowed.ndim-1)
    stop = -jnp.expm1(-width/length)
    if sphere is not None:
        # In a sphere the area can be smallest at the starting radius.
        # Average that constraint at two Gauss nodes in path probability.
        def bound(q):
            r = right + length*jnp.log1p(-q*stop)
            return jnp.minimum(smallest, (sphere*r**2)[..., :, None])

        offset = .5/3.**.5
        smallest = .5*(bound(.5-offset) + bound(.5+offset))
    gap = jnp.maximum(0., left[..., None, :] - right[..., :, None])
    one_way = jnp.where(upper, smallest, 0.) * jnp.exp(-gap/length)
    one_way *= stop[..., None, :] * stop[..., :, None]
    return one_way + jnp.swapaxes(one_way, -1, -2)


def resolution(distance, length):
    """Preserve the planar diffusivity for a linear profile on a coarse grid."""
    z = .5*distance/length
    return jnp.tanh(z)/jnp.where(z > 0., z, 1.)


def active(model):
    """Does any mechanism circulate material inside these clouds?"""
    renewal = model.beam is not None and model.beam.renewal > 0.
    return model.internal is not None and (model.internal.mixing > 0. or renewal)


def rates(law, weights, volume, radius, dispersion, beam=None):
    """Mass exchanged each way per second per gram in the stream."""
    total = volume.sum(-1, keepdims=True)
    share = volume/jnp.where(total > 0., total, 1.)
    right = jnp.cbrt(jnp.cumsum(share, axis=-1))
    left = jnp.concatenate((jnp.zeros_like(right[..., :1]), right[..., :-1]), axis=-1)
    cross = left**2 + right**2
    area = jnp.where(right > 0., cross + left*right, 1.)
    width = share/area
    center = .75*(left + right)*cross/area
    length = law.mixing_length

    # Area times the smaller one-way mass flux, divided by total mass.
    flux = jnp.asarray(weights)*dispersion/jnp.where(share > 0., share, 1.)
    flux *= 1.5*law.mixing/jnp.where(radius > 0., radius, 1.)[..., None]
    rate = jnp.minimum(flux[..., :-1], flux[..., 1:])*right[..., :-1]**2
    rate *= resolution(jnp.diff(center, axis=-1), length)
    rates = connections(left, right, width, length, rate, sphere=flux)
    if beam is not None and beam.renewal:
        # Each side supplies at most rho*sigma/sqrt(2*pi) per area.
        current = jnp.asarray(weights)*dispersion/jnp.where(share > 0., share, 1.)
        capacity = 3.*right[..., :-1]**2*jnp.minimum(current[..., :-1], current[..., 1:])
        capacity /= jnp.sqrt(2.*jnp.pi)*jnp.where(radius > 0., radius, 1.)[..., None]
        first = 0 if beam.renewal_from == "core" else len(weights)-2
        spare = capacity[..., -1]-rates[..., -1, :].sum(-1)
        # The direct path from the core must fit through EVERY boundary.
        # Count all existing paths starting inside and ending outside it.
        for i in range(first, len(weights)-2):
            used = rates[..., :i+1, i+1:].sum(axis=(-2, -1))
            spare = jnp.minimum(spare, capacity[..., i]-used)
        spare = jnp.maximum(0., spare)
        added = beam.renewal*spare*beam.active(len(radius))[:, None]
        rates = rates.at[..., first, -1].add(added).at[..., -1, first].add(added)
    return rates


def fractions(rate, weights, dt):
    """Fraction of each donor column ending in each receiving layer.

    Count up to two Poisson jumps, including the possibility of staying
    put. For two layers the first jump already gives complete mixing.
    """
    jump = rate/jnp.asarray(weights)
    leave = jump.sum(-2)
    frequency = leave.sum(-1) if len(weights) == 2 else 2.*leave.max(-1)
    clock = frequency[..., None, None]
    eye = jnp.eye(len(weights))
    event = eye + (jump - eye*leave[..., None, :])/jnp.where(clock > 0., clock, 1.)
    x = dt*clock
    none = jnp.exp(-x)
    any_jump = -jnp.expm1(-x)
    if len(weights) == 2:
        F = none*eye + any_jump*event
    else:
        one = jnp.minimum(any_jump, x*none)
        F = none*eye + one*event + (any_jump-one)*(event @ event)
    return F, 1. - jnp.diagonal(F, axis1=-2, axis2=-1)


def step(g, U, ions, extra, model, dt, *, predict=None):
    """Move every extensive inventory with the same mass fractions."""
    C, K = extra.cold, extra.cloud_K
    weights = model.layers
    a = matter.phases(g, U, ions, extra, weights, model.displacement)
    volume, radius = matter.cloud_volumes(a, extra, weights)
    mass = C[..., 0, None]*jnp.asarray(weights)
    motions = K
    if predict is not None:
        # Estimate the end-of-step geometry. Mixing conserves total volume.
        volume = (predict @ volume[..., None])[..., 0]
        motions = (predict @ motions[..., None])[..., 0]
    dispersion = jnp.sqrt((GAMMA-1.)*motions/jnp.where(mass > 0., mass, 1.))
    rate = rates(model.internal, weights, volume, radius, dispersion, model.beam)
    F, moved = fractions(rate, weights, dt)
    mixed = F @ matter.layers(C[..., 5:], weights)
    new = C.at[..., 5:].set(mixed.reshape(C[..., 5:].shape))
    change = moved.max(-1)
    if model.cloud_trace:
        change *= jnp.minimum(1., C[..., 0]/(model.cloud_trace*U[:, 0]))
    V = None if extra.cloud_V is None else (F @ extra.cloud_V[..., None])[..., 0]
    extra = extra._replace(cold=new, cloud_K=(F @ K[..., None])[..., 0], cloud_V=V)
    return extra, change.max(), F
