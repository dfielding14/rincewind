"""Redistribute cloud layers and their optional reservoirs in binary events."""

from functools import partial

import jax.numpy as jnp

from .. import cloud_internal, cloud_skin, cloud_sources, clouds, kinetic
from ..physics import GAMMA
from . import internal, matter, medium, response


def _deposit(model, width, k, parents, row, product, meetings, energy):
    """Stir each merger product before pooling it with unrelated residents."""
    weights = jnp.asarray(model.layers)
    cells = jnp.arange(row.shape[1])
    source = model.internal.collision*energy
    gain = jnp.zeros_like(row[..., 0]).at[product, cells].add(meetings*source)
    layers = gain[..., None]*weights
    C = internal.shift(row[..., :width], layers, model.layers, fixed_volume=model.response is not None)
    row = row.at[..., :width].set(C)
    if model.response is not None:
        return row.at[..., k].add(layers)
    count = parents[..., 4:5]

    def pair(x):
        one = x/jnp.where(count > 0., count, 1.)
        return one[:, None]+one[None, :]

    H = matter.layers(parents[..., 5:width], model.layers)[..., -1]
    change = cloud_internal.stirring_gain(pair(parents[..., k]), pair(H), source[..., None]*weights)
    dK = jnp.zeros_like(layers).at[product, cells].add(meetings[..., None]*change)
    row = row.at[..., k].add(dK)
    # The last column integrates reversible work with the same RK weights.
    return row.at[..., -1].add(dK.sum(-1)-gain)


def advance(g, hot, extra, model, cooling, fields, time, dt, heating, *, sort):
    """Advance one population half-step, including any deferred layer heat."""
    law, weights = model.clouds, model.layers
    skin = weights if model.exchange_depth < 1. else None
    KL = None if model.turbulence is None else extra.KL
    q = cloud_sources._gas(hot, g.volume, g.phi, KL)
    pressure = cloud_sources._pressure(q, g.volume, KL, True)
    ambient = cloud_sources._fields(fields, hot[:, 0], KL, model.wake)
    row = clouds.pack_moments(extra.cold, law, extra._asdict())
    width = row.shape[-1]
    columns = [row]

    def append(x):
        if x is None:
            return None
        start = sum(value.shape[-1] for value in columns)
        columns.append(x)
        return slice(start, start+x.shape[-1])

    k = append(extra.cloud_K)
    v = append(extra.cloud_V)
    heat = append(matter.streams(heating[:, 1:], weights)) if jnp.ndim(heating) == 2 else None
    deposit = None
    if model.internal is not None and model.internal.collision:
        deposit = partial(_deposit, model, extra.cold.shape[-1], k)
        columns.append(jnp.zeros_like(row[..., :1]))
    row = jnp.concatenate(columns, axis=-1)

    def states(data, elapsed):
        C, moments = clouds.split_moments(data[..., :width], law)
        K = None if k is None else data[..., k]
        density = None if v is None else response.density(C[..., 0], data[..., v], skin)
        if K is not None:
            C = internal.shift(C, -GAMMA*K, weights)
        T, _ = cloud_skin.temperatures(C, weights, law.temperature)
        return clouds.local(q, C, law, cooling, volume=g.volume, position=g.center,
                            time=time+elapsed, confining=pressure, temperature=T,
                            fields=ambient, skin=skin, cloud_K=K, cloud_density=density, **moments)

    row, book, peak = kinetic.advance(row, dt, law, cooling, states, sort=sort, deposit=deposit)
    if law.retained_mass:
        # Pooling can hide an invalid inventory in one of the donors.
        fraction = clouds.retained_fraction(extra.cold, extra.retained_mass)
        peak = jnp.where(jnp.all(jnp.isfinite(fraction)), peak, jnp.inf)
    C, moments = clouds.split_moments(row[..., :width], law, projected=True)
    extra = extra._replace(cold=C, **moments)
    if k is not None:
        extra = extra._replace(cloud_K=row[..., k])
    if v is not None:
        extra = extra._replace(cloud_V=row[..., v])
    if heat is not None:
        heating = jnp.column_stack((heating[:, 0], matter.flatten(row[..., heat])))
    loss = book.collision_loss
    if deposit is not None:
        gain = model.internal.collision*loss
        extra = medium.record(extra, internal_collision=gain, internal_drive=gain,
                              internal_work=row[..., -1])
        loss = loss-gain
    extra = medium.record(extra, splits=book.fragment, mergers=book.coagulate,
                          collision_loss=loss, projection_loss=book.projection_loss)
    return extra, loss.sum(), peak, heating
