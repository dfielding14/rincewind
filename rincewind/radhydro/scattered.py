"""Coherent transport scattering in independent photon groups."""

import jax
import jax.numpy as jnp


def redistribute(area, primary, emit, *, tol=1.e-7, limit=128, guess=None, velocity=None):
    """Solve repeated scattering with global photon conservation at each sweep.

    area is the transport scattering area [..., group] in cm². First sweep
    all primary light including any initial photon inventory. Both primary
    and emit(source) return (scalar flux, radial flux, ...), group last in each
    array. Use the same total extinction in each sweep. Emit only the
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

    direct = area*primary[0]
    supply = total(direct)
    source = direct
    if guess is not None:
        trial = area*jnp.maximum(guess, 0.)
        count = total(trial)
        source = jnp.where(count > 0., trial*(supply/jnp.where(count > 0., count, 1.)), direct)

    def step(state):
        n, source, _, _ = state
        secondary = emit(source)
        scatter = area*secondary[0]
        lost = total(source-scatter)
        # Scale the entire secondary field so true absorption, escape
        # and storage exactly balance the primary photons scattered.
        gain = supply/jnp.where(lost > 0., lost, 1.)
        if velocity is not None:
            # At fixed velocity the conservation condition is still linear
            # in gain. Iterate its small dependence on the total impulse.
            def correct(_, gain):
                beta = velocity(primary[1]+gain*secondary[1])
                work0 = total(beta*area*primary[1])
                work1 = total(beta*area*secondary[1])
                return (supply-work0)/jnp.where(lost+work1 > 0., lost+work1, 1.)
            gain = jax.lax.fori_loop(0, 6, correct, gain)
        field = jax.tree.map(lambda x, y: x + gain*y, primary, secondary)
        updated = direct+gain*scatter
        invalid = jnp.any((lost <= 0.) & (supply > 0.)) | jnp.any(gain < 0.)
        if velocity is not None:
            beta = velocity(field[1])
            updated -= beta*area*field[1]
            invalid |= jnp.any(abs(beta) >= 1.)
        residual = updated-gain*source
        scale = jnp.where(supply > 0., supply, 1.)
        error = jnp.max(total(abs(residual))/scale)
        invalid |= jnp.any(updated < 0.) | jnp.any(abs(total(residual)) > 1.e-12*scale)
        error = jnp.where(invalid, jnp.inf, error)
        return n+1, updated, field, error

    def repeat(state):
        n, _, _, error = state
        return (n < limit) & jnp.isfinite(error) & (error > tol)

    active = jnp.where(jnp.any(supply > 0.), 1., 0.)
    n, _, field, error = jax.lax.while_loop(repeat, step, (0, source, primary, active))
    return field, error, n
