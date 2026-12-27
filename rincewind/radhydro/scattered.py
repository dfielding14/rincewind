"""Coherent transport scattering in independent photon groups."""

import jax
import jax.numpy as jnp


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
