"""Finite-scale Rayleigh–Taylor growth on a graded mesh. See docs/filtered-rt.md."""

import jax
import jax.numpy as jnp


def _one_sided(a, dp, drho):
    """Apply q -> a*q + d from both ends using parallel prefix sums."""
    def compose(first, second):
        a1, d1 = first
        a2, d2 = second
        return a2*a1, a2*d1 + d2

    terms = a[:, None], jnp.stack((dp, drho), axis=1)
    inner = jax.lax.associative_scan(compose, terms)[1]
    outer = jax.lax.associative_scan(compose, terms, reverse=True)[1]
    return jnp.pad(inner, ((1, 0), (0, 0))), jnp.pad(outer, ((0, 1), (0, 0)))


def frequency(rho, dp, centers, active, f):
    """Uncapped RT rate given pressure differences and log-radius width f > 0."""
    ds = jnp.log1p(jnp.diff(centers)/centers[:-1])
    ok = active[1:] & active[:-1]
    # Linear interpolation in log radius gives an exact exponential average
    # of each slope. Reset both sweeps at blocked faces (flat continuation).
    a = jnp.where(ok, jnp.exp(-ds/f), 0.)
    w = jnp.where(ok, -jnp.expm1(-ds/f)/ds, 0.)
    inner, outer = _one_sided(a, w*dp, w*jnp.diff(rho))
    # f * slope = center - inner mean, or outer mean - center.
    mean_rho = rho + .5*f*(outer[:, 1]-inner[:, 1])
    grad = .5*(outer+inner)
    return jnp.sqrt(jnp.maximum(0., -grad[:, 0]*grad[:, 1]))/(centers*mean_rho)
