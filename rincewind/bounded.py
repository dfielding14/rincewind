"""Conservative transport of coupled specific quantities at fixed cell mass."""

import jax
import jax.numpy as jnp


def exchange(y, mass, link, cap, dt):
    """Return new specific quantities and signed outward face transfers.

    Each column of y carries one quantity per unit mass on at least two
    cells with positive mass. Interior faces have a nonnegative shared
    link [mass/time] and finite nonnegative caps [quantity/time] for each
    column. The two end faces are insulated. A common backward Euler
    operator preserves convex constraints, including ion sums and bounds
    on the length in the pair (k, k L).
    """
    left, right = mass[:-1], mass[1:]
    reduced = left*right/(left+right)
    b = dt*link
    weight = reduced*(b/(reduced+b))
    jump = -jnp.diff(y, axis=0)
    allowed = jnp.where(b[:, None] > 0., dt*cap, 0.)
    pad = ((1, 1), (0, 0))
    limits = jnp.pad(allowed, pad)

    # H = weight * (jump + H_prev/M_left + H_next/M_right).
    # Choose a weight that maps all allowed transfers back inside their
    # bounds. This contraction gives bounded H without clipping its columns.
    bound = abs(jump) + limits[:-2]/left[:, None] + limits[2:]/right[:, None]
    limited = weight[:, None]*bound > allowed
    upper = allowed/jnp.where(limited, bound, 1.)
    weight = jnp.where(limited, upper, weight[:, None]).min(axis=1)

    # Include the insulated ends in the system so two cells suffice.
    lo = jnp.pad(-weight/left, (1, 1))
    hi = jnp.pad(-weight/right, (1, 1))
    rhs = jnp.pad(weight[:, None]*jump, pad)
    H = jax.lax.linalg.tridiagonal_solve(lo, jnp.ones_like(lo), hi, rhs)
    return y-jnp.diff(H, axis=0)/mass[:, None], H
