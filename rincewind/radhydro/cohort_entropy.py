"""Entropy produced when two groups of stripped gas mix with frozen species."""

import jax.numpy as jnp

from ..physics import GAMMA
from . import matter


def _safe(x):
    return jnp.where(x > 0., x, 1.)


def _contrast(x, y, step):
    """Sum x_i log[(x_i / X) / (y_i / Y)] over each adjacent pair."""
    X = x[:-step] + x[step:]
    Y = _safe(y[:-step] + y[step:])
    cost = 0.
    tiny = jnp.finfo(float).tiny
    for i in (slice(None, -step), slice(step, None)):
        p, q = x[i]/_safe(X), y[i]/Y
        # Subtract the zero sum of p - q. Each term is now positive,
        # even if the larger stream's fractions both round to one.
        relative = jnp.log(jnp.maximum(p, tiny))-jnp.log(jnp.maximum(q, tiny))
        exact = p*relative - (p-q)
        # Near equality the leading term is quadratic in the contrast.
        r = (p-q)/_safe(p+q)
        series = (p+q)*r*r*(1. + r*(1.+r)*(1./3. + r*r/5.))
        cost += jnp.where(jnp.abs(r) < .01, series, exact)
    return X*cost


def produced(particles, energy, volume, heat, step):
    """Entropy increase in k_B at fixed volume, per shell and cloud layer.

    The last axis of particles counts each charge state and free electrons.
    Successive ages of each stream are 'step' places apart on the first axis.
    """
    N = particles.sum(-1)
    total = N[:-step] + N[step:]
    recoil = jnp.log1p(heat/_safe(energy[:-step]+energy[step:]))
    temperature = _contrast(N, energy, step) + total*recoil
    density = _contrast(particles, volume[..., None], step).sum(-1)
    cost = temperature/(GAMMA-1.) + density
    return jnp.where((N[:-step] > 0.) & (N[step:] > 0.), cost, 0.)


def costs(model, old, plasma, parents, step):
    """Total entropy cost for [adjacent age pair, birth mixture and parent]."""
    from .stripped import _joined

    cloud = old.cold[parents:]
    layer = matter.layers(cloud[..., 5:], model.layers)
    x = layer[..., :len(plasma.weight)]
    particles = jnp.concatenate((x*plasma.weight, (x @ plasma.electrons)[..., None]), axis=-1)
    H = layer[..., -1]
    energy = H/GAMMA
    if old.cloud_K is not None:
        energy = energy - old.cloud_K[parents:]
    loss = _joined(cloud[:-step], cloud[step:])
    heat = loss[..., None]*jnp.asarray(model.layers)
    if old.cloud_V is None:
        # V is proportional to total H under a common pressure.
        # Undo the expansion adiabatically to compare at fixed volume.
        volume = H
        total = H[:-step] + H[step:]
        heat = total/GAMMA * jnp.expm1(GAMMA*jnp.log1p(heat/_safe(total)))
    else:
        volume = old.cloud_V[parents:]
    s = produced(particles, energy, volume, heat, step)
    return s.sum(axis=(1, 2)).reshape(-1, step)


def choose(model, old, plasma, parents, step):
    """Use one decision along the flow so each stream can move coherently."""
    clock = model.stripped.cohorts
    score = costs(model, old, plasma, parents, step)
    score = score.at[:clock.entropy_after].set(jnp.inf)
    # A globally empty group can leave room without combining any gas.
    full = jnp.any(old.cold[parents:, :, 0] > 0., axis=1).reshape(-1, step)
    score = jnp.where(full[1:] & full[:-1], score, -1.)
    return clock.count - 1 - jnp.argmin(score[::-1], axis=0)
