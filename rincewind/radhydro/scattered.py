"""Coherent transport scattering in independent photon groups."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import coupling, rays


def redistribute(area, primary, emit, *, tol=1.e-7, limit=256, guess=None, velocity=None):
    """Iterate a nonnegative source, balancing photon counts and signed work.

    area is the transport scattering area [..., group] in cm². First sweep
    all primary light including any initial photon inventory. Both primary
    and emit(source) return (scalar flux, radial flux, ...), group last in
    each array. Use the same total extinction in each sweep. Emit only the
    specified isotropic source in photons/s, starting with zero inventory.

    For work, transport both number and energy divided by group energy.
    velocity(radial) returns zero for the number groups and the midpoint
    phase speed divided by c for the energy groups.
    Return (total light, relative source residual, iterations). Accept
    only if residual <= tol. The residual is an L1 sum per group
    relative to first-scattered light. See docs/dust-scattering.md.
    """
    def total(x):
        return x.sum(axis=tuple(range(area.ndim-1)))

    def positive(x):
        return jnp.where(x > 0., x, 1.)

    direct = area*primary[0]
    supply = total(direct)
    source = direct
    if guess is not None:
        trial = area*jnp.maximum(guess, 0.)
        count = total(trial)
        source = jnp.where(count > 0., trial*(supply/positive(count)), direct)

    def step(state):
        n, source, previous, change, _, _ = state
        secondary = emit(source)
        scatter = area*secondary[0]
        lost = total(source-scatter)
        # Scale only the secondary field to restore absorption, escape
        # and storage of the primary photons scattered.
        gain = jnp.where(lost > 0., supply/positive(lost), 1.)
        if velocity is not None:
            # At fixed velocity the conservation condition is linear
            # in gain. Iterate its small dependence on the total impulse.
            def correct(_, gain):
                beta = velocity(primary[1]+gain*secondary[1])
                work0 = total(beta*area*primary[1])
                work1 = total(beta*area*secondary[1])
                # A first trial deep inside opaque material can imply
                # almost no escape. Limit the kick until light diffuses out.
                power = supply-work0
                return power/positive(jnp.maximum(lost+work1, .5*power))
            gain = jax.lax.fori_loop(0, 6, correct, jnp.ones_like(supply))
        field = jax.tree.map(lambda x, y: x + gain*y, primary, secondary)
        updated = direct+gain*scatter
        trap = (total(abs(source-scatter)) == 0.) & (supply > 0.)
        invalid = jnp.any(trap | (gain < 0.))
        if velocity is not None:
            beta = velocity(field[1])
            updated -= beta*area*field[1]
            invalid |= jnp.any(abs(beta) >= 1.)
        residual = updated-gain*source
        error = jnp.max(total(abs(residual))/positive(supply))
        unbalanced = jnp.any(abs(total(residual)) > 1.e-12*positive(supply))
        error = jnp.where(unbalanced, jnp.maximum(error, 1.), error)
        error = jnp.where(invalid | jnp.any(updated < 0.), jnp.inf, error)

        # A two-point secant estimate accelerates the spatial profile
        # in slowly diffusing groups. Only the next trial is extrapolated.
        x = source/positive(total(source))
        power = total(updated)
        delta = updated/positive(power) - x
        slope = change - delta
        ratio = total((x-previous)*slope)/positive(total(slope*slope))
        advance = jnp.where(n > 0, jnp.clip(ratio, 1., 1.e4), 1.)
        trial = jnp.maximum(0., updated + power*(advance-1.)*delta)
        return n+1, trial, x, delta, field, error

    def repeat(state):
        n, *_, error = state
        return (n < limit) & jnp.isfinite(error) & (error > tol)

    active = jnp.where(jnp.any(supply > 0.), 1., 0.)
    zero = jnp.zeros_like(source)
    first = 0, source, zero, zero, primary, active
    n, _, _, _, field, error = jax.lax.while_loop(repeat, step, first)
    return field, error, n


class Budget(NamedTuple):
    error: jax.Array
    work: jax.Array        # signed power per moving phase
    escaped: jax.Array     # total outgoing power
    shielded: jax.Array    # power taken by the fixed screen


def pair(x):
    """Transport number and energy / nominal photon energy in parallel."""
    return jnp.concatenate((x, x), axis=-1)


def solve(p, opt, g, chords, a, fixed, source, dt, stars, stored, incident):
    """Scatter in the wind and inside clumps, with the same total extinction."""
    from .irradiance import exposure
    from .reactions import _midpoint

    photon = p.plasma.photon
    weights = opt.medium.layers
    k = len(photon)
    _, volume, diameter, paths, area = fixed
    extinction = source.area + area
    eta = pair(source.eta)

    def sweep(stars, wind, sky, old, own):
        light, outer = coupling.transport(g, chords, pair(source.opacity),
                                          stars, wind, sky, old, dt)
        factor = eta/g.volume[:, None, None]
        scalar = factor*light.path[:, None] + own
        radial = factor*light.radial[:, None]
        return scalar, radial, light, outer

    first = sweep(pair(stars), pair(source.wind), pair(p.background), stored, pair(source.own))
    empty = jax.tree.map(jnp.zeros_like, stored)
    dark = jnp.zeros(2*k)

    def emit(q):
        own = jnp.zeros_like(q)
        if opt.medium.clouds is not None:
            _, local = exposure(weights, volume, diameter, paths,
                                pair(extinction[:, 1:]), q[:, 1:])
            own = own.at[:, 1:].set(local)
        return sweep(dark, (eta*q).sum(1), dark, empty, own)

    def velocity(radial):
        kick = dt*((extinction*radial[..., k:]) @ (photon/rays.C))
        v = _midpoint(weights, a.mass, a.velocity, kick)
        return v[..., None]/rays.C*(jnp.arange(2*k) >= k)

    guess = None if incident is None else pair(incident.reshape(area.shape))
    total, error, _ = redistribute(pair(area), first, emit, guess=guess,
                                   tol=opt.field_tol, velocity=velocity)
    flux, radial, light, outer = total
    work = (area*radial[..., k:]*velocity(radial)[..., k:]) @ photon
    screened = 0. if p.screen is None else (p.screen*light.path[:, k:]).sum(0) @ photon
    budget = Budget(error, work, light.escaped[k:] @ photon, screened)
    boundary = light.boundary
    if boundary is not None:
        # Exit faces count photons. Axial momentum uses the shifted energy.
        boundary = jnp.concatenate((boundary[:3, :k], boundary[3:, k:]))
    beam = rays.Light(light.path[:, :k], light.radial[:, k:], light.escaped[:k],
                      light.stored, boundary)
    return flux[..., :k], flux[..., k:], radial[..., k:], beam, outer[:k], budget
