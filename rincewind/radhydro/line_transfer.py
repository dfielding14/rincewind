"""Frequency-averaged transfer through a uniform sphere with continuum opacity."""

from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from ..radiation.clouds import sphere_weights

STEP = 1./8.
START = -1.75
X = np.expm1(np.arange(START, 20.+STEP, STEP))
Y = np.linspace(0., 1., 33)


@lru_cache(maxsize=1)
def _table():
    """Tabulate inverse net loss and the mean path per escaping photon.

    x = line depth / (1 + dust depth), y = dust depth / (1 + dust depth).
    The transformed functions vary slowly even for very opaque clouds.
    """
    v, w = np.polynomial.legendre.leggauss(80)
    profile = np.exp(-(4.*(v+1.))**2)
    w *= profile/(profile @ w)
    dust = Y[:-1]/(1.-Y[:-1])
    line = X[:, None]*profile
    tau = dust[None, :, None]+(1.+dust[None, :, None])*line[:, None, :]
    escape, path = [f @ w for f in sphere_weights(tau)]
    total = 1./(escape + dust*path)
    # At infinite continuum optical depth photons travel one mean free path.
    limit = 1./((1./(1.+line)) @ w)
    return np.column_stack((total, limit)), np.column_stack((path/escape, X*0.+2./3.))


def transfer(depth, dust):
    """Return net loss probability, derivative in line depth, and dust/escape.

    Depths are along a diameter. Allow weak inversion, limiting amplification
    at depth/(1+dust) = X[0]. Strong masers are outside this approximation.
    """
    x = depth/(1.+dust)
    bounded = jnp.clip(x, X[0], X[-1])
    i = ((jnp.log1p(bounded)-START)/STEP).astype(int).clip(0, len(X)-2)
    y = (len(Y)-1)*jnp.asarray(dust)/(1.+dust)
    j = y.astype(int).clip(0, len(Y)-2)
    basis = jnp.asarray(X)
    dx = basis[i+1]-basis[i]

    def sample(table):
        t = jnp.asarray(table)
        a = t[i,j] + (y-j)*(t[i,j+1]-t[i,j])
        b = t[i+1,j] + (y-j)*(t[i+1,j+1]-t[i+1,j])
        slope = (b-a)/dx
        return a + (bounded-basis[i])*slope, slope

    loss, path = _table()
    inverse, slope = sample(loss)
    probability = 1./inverse
    derivative = jnp.where(x == bounded, -slope*probability**2/(1.+dust), 0.)
    return probability, derivative, dust*sample(path)[0]
