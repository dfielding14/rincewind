"""Coherent transport scattering in independent photon groups."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import coupling, layers, matter, rays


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


def response(source, fixed, weights):
    """Response to unit outside flux and internal emission after all scatterings."""
    _, volume, diameter, paths, s = fixed
    a, eta, own = source.area, source.eta, source.own
    if paths is None:
        # Sum the probability of returning to the same uniform cloud.
        denominator = a + s*eta
        factor = 1. + s*(1.-eta)/jnp.where(denominator > 0., denominator, 1.)
        return eta*factor, own*factor

    def cold(x):
        return matter.streams(x[:, 1:], weights)

    def cloud(path, tau, absorb, scatter, external, inside):
        # A column is the flux when one layer reemits all incident light.
        eye = jnp.eye(len(weights))
        def column(unit):
            source = (path.fraction*unit)[:, None]*tau
            return layers.transfer(path, tau, source).own
        response = jax.vmap(column)(eye).transpose(2, 1, 0)
        # Loss from a layer is escape plus absorption plus exchange with
        # other layers. This sum avoids 1 - return when nearly opaque.
        off = response*(1.-eye)
        loss = external.T + off.sum(-1) + absorb.T*(response*eye).sum(-1)
        matrix = eye - (off*scatter.T[:, None, :])/loss[..., None]
        rhs = jnp.stack((external.T, inside.T), axis=-1)
        solved = jnp.linalg.solve(matrix, rhs/loss[..., None])
        return solved[..., 0].T, solved[..., 1].T

    tau = diameter[..., None, None]*cold(a+s)/jnp.where(volume > 0., volume, 1.)[..., None]
    norm = jnp.where(a+s > 0., a+s, 1.)
    b, y = jax.vmap(jax.vmap(cloud))(paths, tau, cold(a/norm), cold(s/norm),
                                     cold(eta), cold(own))
    return eta.at[:, 1:].set(matter.flatten(b)), own.at[:, 1:].set(matter.flatten(y))


def solve(p, opt, g, chords, a, fixed, source, dt, stars, stored, incident):
    """Scatter each transfer group in the wind and inside every cloud.

    Stars and intrinsic emission are on the transfer grid. The previous
    band flux seeds only a trial spatial profile in each independent group.
    """
    from .reactions import _midpoint

    photon, sky, screen = p.plasma.photon, p.background, p.screen
    groups = p.medium.molecular
    if groups is not None:
        photon, sky = photon[groups.parent], groups.split(sky)
        if screen is not None:
            screen = screen[..., groups.parent]
        if incident is not None:
            incident = groups.split(incident)
    weights = opt.medium.layers
    k = len(photon)
    area, eta = fixed[-1], source.eta
    b, y = response(source, fixed, weights)
    extinction = eta*(source.area+area)
    # Effective area for a scattered photon to leave its parent cloud.
    scatter = area*eta*b
    wind = source.wind+(eta*area*y).sum(1)

    def sweep(stars, wind, sky, old):
        light, outer = coupling.transport(g, chords, pair(source.opacity),
                                          stars, wind, sky, old, dt)
        factor = 1./g.volume[:, None, None]
        return factor*light.path[:, None], factor*light.radial[:, None], light, outer

    first = sweep(pair(stars), pair(wind), pair(sky), stored)
    empty = jax.tree.map(jnp.zeros_like, stored)
    dark = jnp.zeros(2*k)

    def emit(q):
        return sweep(dark, q.sum(1), dark, empty)

    def velocity(radial):
        kick = dt*((extinction*radial[..., k:]) @ (photon/rays.C))
        v = _midpoint(weights, a.mass, a.velocity, kick)
        return v[..., None]/rays.C*(jnp.arange(2*k) >= k)

    guess = None if incident is None else pair(incident.reshape(area.shape)[:, :1])
    total, error, _ = redistribute(pair(scatter), first, emit, guess=guess,
                                   tol=opt.field_tol, velocity=velocity)
    flux, radial, light, outer = total
    beta = velocity(radial)[..., k:]
    count = b*flux[..., :k]+y
    # All layers share one velocity. Only the scattered part of the
    # internal field pays for mechanical work.
    energy = b*flux[..., k:]+y - beta*(b-eta)*radial[..., k:]
    radial = eta*radial[..., k:]
    work = (area*radial*beta) @ photon
    screened = 0. if screen is None else (screen*light.path[:, k:]).sum(0) @ photon
    budget = Budget(error, work, light.escaped[k:] @ photon, screened)
    boundary = light.boundary
    if boundary is not None:
        # Exit faces count photons. Axial momentum uses the shifted energy.
        boundary = jnp.concatenate((boundary[:3, :k], boundary[3:, k:]))
    beam = rays.Light(light.path[:, :k], light.radial[:, k:], light.escaped[:k],
                      light.stored, boundary)
    return count, energy, radial, beam, outer[:k], budget
