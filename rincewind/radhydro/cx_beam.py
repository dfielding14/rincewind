"""Oxygen returns after passage through a finite column of atomic H."""

from math import factorial

import jax
import jax.numpy as jnp


def _moments(t):
    """Integrals on [0, 1] of exp(-t*u) times the Bernstein polynomials.

    B, G, H, A, M, C use weights 1, 1-u, u, (1-u)²/2, u(1-u), u²/2.
    Integration by parts gives the recurrence. For t < 1 start from
    the series for A to avoid cancellation between nearly equal rates.
    """
    e = jnp.exp(-t)
    inv = 1./jnp.maximum(t, 1.)
    b = (1.-e)*inv
    g, h = (1.-b)*inv, (b-e)*inv
    a, m, c = (.5-g)*inv, (g-h)*inv, (h-.5*e)*inv

    x = jnp.minimum(t, 1.)
    A = 0.
    for k in reversed(range(16)):
        A = 1./factorial(k+3)-x*A
    G = .5-x*A
    B = 1.-x*G
    H, M = B-G, G-2.*A
    C = .5*(H-M)
    return tuple(jnp.where(t < 1., s, l)
                 for s, l in zip((B, G, H, A, M, C), (b, g, h, a, m, c)))


def passage(tau):
    """Return P[..., final, initial] for charges 5, 6, 7, 8 in that order.

    tau[..., q-6] = sigma[q] * N_HI. Charge 5 is absorbing. P is the
    exponential of the single-capture generator. Its entries are divided
    differences of exp(-tau) times the optical depths traversed. Sorting
    the nodes within each difference gives positive formulas even when
    the depths coincide. See docs/interface-cx.md for the construction.
    """
    t6, t7, t8 = jnp.moveaxis(tau, -1, 0)
    p, r = jnp.minimum(t6, t7), abs(t6-t7)
    s, u = jnp.minimum(t7, t8), abs(t7-t8)
    b, c, d = jnp.moveaxis(jnp.sort(tau), -1, 0)
    y, z = c-b, d-c
    spread = jnp.where(d > b, d-b, 1.)
    v = z/spread
    w = jnp.where(d > b, y/spread, 1.)
    B, G, H, A, M, C = _moments(jnp.stack((p, r, u, b, y, z)))
    ep, eb, ey = jnp.exp(-p), jnp.exp(-b), jnp.exp(-y)

    one67 = t7*ep*B[1]
    one78 = t8*jnp.exp(-s)*B[2]
    two57 = p*(p*H[0]+ep*r*G[1])
    two68 = t7*t8*eb*(w*H[4]+v*ey*G[5])
    tail = z*(w*C[4]+v*ey*A[5])
    three58 = b**3*C[3]+b*eb*(b*y*A[4]+c*(y*M[4]+tail))

    def row(*values):
        return jnp.stack(values, axis=-1)

    zero = jnp.zeros_like(t6)
    return jnp.stack((row(1.+zero, -jnp.expm1(-t6), two57, three58),
                      row(zero, jnp.exp(-t6), one67, two68),
                      row(zero, zero, jnp.exp(-t7), one78),
                      row(zero, zero, zero, jnp.exp(-t8))), axis=-2)


def captures(returns):
    """Number of captures q=6,7,8 per incident ion q=5,6,7,8.

    Count a crossing of q only if the ion starts at or above q and
    ends below it. One encounter can contribute to all three counts.
    """
    return jnp.triu(jnp.cumsum(returns, axis=-2)[..., :3, :], k=1)


@jax.vmap
def population(x, up, down, jump, returns, sink):
    """Positive backward Euler for one diffuse oxygen ladder, in units of dt.

    Up, down and Auger rates compete with returns spanning up to three
    charges. Eliminate one state at a time. Carry the column sums of
    the implicit matrix separately so large rates never cancel on a pivot.
    """
    rates = jnp.diag(up[:-1], -1)+jnp.diag(down[1:], 1)+jnp.diag(jump[:-2], -2)
    rates = rates.at[5:, 5:].add(jnp.triu(returns, k=1))
    index = jnp.arange(len(x))

    def eliminate(i, state):
        rhs, matrix, loss = state
        out = jnp.where(index > i, matrix[:, i], 0.)
        pivot = loss[i]+out.sum()
        row = jnp.where(index > i, matrix[i]/pivot, 0.)
        value = rhs[i]/pivot
        rhs = rhs.at[i].set(value)+out*value
        matrix = matrix.at[i].set(row)+out[:, None]*row
        return rhs, matrix, loss+loss[i]*row

    rhs, matrix, _ = jax.lax.fori_loop(0, len(x), eliminate, (x, rates, 1.+sink))

    def substitute(k, result):
        i = len(x)-1-k
        return result.at[i].add(matrix[i] @ result)

    return jax.lax.fori_loop(0, len(x), substitute, rhs)
