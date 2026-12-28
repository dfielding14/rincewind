"""Redistribute cloud layers and their optional reservoirs in binary events."""

from functools import partial

import jax.numpy as jnp

from .. import cascade, cloud_internal, cloud_skin, cloud_sources, clouds, kinetic
from ..physics import GAMMA
from . import internal, matter, medium, occupied, response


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
    if model.displacement:
        row = row.at[..., -2].add(gain)
    # The last column integrates reversible work with the same RK weights.
    return row.at[..., -1].add(dK.sum(-1)-gain)


def _merger_work(g, B, extra, model, P, gain):
    """Share the change in pressure during merger stirring in a fixed volume."""
    weights = model.layers
    fraction = (GAMMA-1.)*gain.sum(0)/(P*g.volume)
    z, mean = occupied.factors(1.+fraction)
    # The products have already received their energy at the old pressure.
    # Apply full adiabatic work to old energy and mean work to new energy.
    H = matter.layers(extra.cold[..., 5:], weights)[..., -1]
    Q = gain[..., None]*jnp.asarray(weights)
    dH = (z-1.)[:, None]*H + (mean-z)[:, None]*Q
    C = internal.shift(extra.cold, dH, weights)
    B = B.at[:, 2].add(-dH.sum((0, 2)))
    # Keep the pooled layer's thermal gas and both wind eddies adiabatic.
    d = (mean/z-1.)[:, None]*Q
    K = z[:, None]*cloud_internal.stirred(extra.cloud_K, H, d)
    KL = cascade.adiabatic(extra.KL, (1.+fraction)**(1./GAMMA))
    extra = medium.record(extra, internal_work=K-extra.cloud_K, eddy_work=cascade.energy(KL-extra.KL))
    return B, extra._replace(cold=C, cloud_K=K, KL=KL), fraction.max()


def conditions(g, B, extra, model, cooling, fields):
    """Build the local cloud state in a fixed diffuse wind."""
    law, weights = model.clouds, model.layers
    skin = weights if model.exchange_depth < 1. else None
    KL = None if model.turbulence is None else extra.KL
    diffuse, hot = occupied.intrinsic(g, B, extra.cold, model.displacement, extra.cloud_V)
    q = cloud_sources._gas(hot, diffuse.volume, g.phi, KL)
    pressure = cloud_sources._pressure(q, diffuse.volume, KL, True)
    ambient = cloud_sources._fields(fields, hot[:, 0], KL, model.wake)

    def local(C, K, V, moments, time):
        density = None if V is None else response.density(C[..., 0], V, skin)
        if K is not None:
            C = internal.shift(C, -GAMMA*K, weights)
        T, _ = cloud_skin.temperatures(C, weights, law.temperature)
        return clouds.local(q, C, law, cooling, volume=g.volume, position=g.center,
                            time=time, confining=pressure, temperature=T, hot_mass=hot[:, 0],
                            fields=ambient, skin=skin, cloud_K=K, cloud_density=density, **moments)

    return local, q[:, 2] if pressure is None else pressure


def coupled(g, B, extra, model, cooling, fields, time, dt, heating, *, sort):
    """Advance a population half-step and return the wind after pressure work."""
    law, weights = model.clouds, model.layers
    local, pressure = conditions(g, B, extra, model, cooling, fields)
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
        n = 2 if model.displacement else 1
        columns.append(jnp.zeros_like(row[..., :n]))
    row = jnp.concatenate(columns, axis=-1)

    def states(data, elapsed):
        C, moments = clouds.split_moments(data[..., :width], law)
        K = None if k is None else data[..., k]
        V = None if v is None else data[..., v]
        return local(C, K, V, moments, time+elapsed)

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
        if model.displacement:
            B, extra, change = _merger_work(g, B, extra, model, pressure, row[..., -2])
            peak = jnp.maximum(peak, change)
    extra = medium.record(extra, splits=book.fragment, mergers=book.coagulate,
                          collision_loss=loss, projection_loss=book.projection_loss)
    return B, extra, loss.sum(), peak, heating


def advance(g, hot, extra, model, cooling, fields, time, dt, heating, *, sort):
    """Advance dilute clouds with a fixed wind state."""
    if model.displacement:
        raise ValueError("Use events.coupled to include wind pressure work")
    return coupled(g, hot, extra, model, cooling, fields, time, dt, heating, sort=sort)[1:]
