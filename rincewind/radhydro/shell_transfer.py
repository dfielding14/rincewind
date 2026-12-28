"""Static line transfer in a sphere with concentric uniform shells."""

import jax.numpy as jnp
import numpy as np


def doppler(width, order):
    """Gaussian profiles and masses on shared nodes in |v|/√2."""
    u, w = np.polynomial.legendre.leggauss(order)
    span = jnp.log(1.1*width.max()/width.min())
    x = .5*(1.+u)*span
    scale = 5.5*width.max()/jnp.expm1(span)
    speed = scale*jnp.expm1(x)
    dv = w*scale*span*jnp.exp(x)/jnp.sqrt(jnp.pi)
    phi = jnp.exp(-(speed/width[:, None])**2)
    # Normalize absorption and emission together to retain reciprocity.
    phi *= (width/(phi @ dv))[:, None]
    return phi, phi*dv/width[:, None]


def _segment(t):
    """Transmission and mean paths for incident and local light, in segment lengths."""
    trans = jnp.exp(-t)
    small = abs(t) < 1.e-3
    safe = jnp.where(small, 1., t)
    incoming = (1.-trans)/safe
    local = jnp.where(small, .5-t*(1/6-t*(1/24-t/120)), (1.-incoming)/safe)
    return trans, jnp.where(small, 1.-t*local, incoming), local


def transfer(grid, depth, dust, width, order=16, *, local=False):
    """Return escape, dust absorption and off-diagonal line coupling.

    Supply layers.geometry, local diameter depths [shell, transition] and
    rms speeds [shell]. Dust and coupling are indexed by emitter, receiver,
    transition. Multiply coupling by receiver depth for signed absorption.
    With local=True, return one minus self absorption in place of escape.
    """
    phi, mass = doppler(width, order)
    ds = grid.length[:, :, None, None]
    tau = depth[:, None, :]*phi[..., None]+dust[:, None, :]
    trans, path, own = _segment(ds*tau[:, None])
    path, own = ds*path, ds**2*own
    n = len(width)
    beta, grain, pair = [], {}, {}
    inner = 1.

    def average(i, ray):
        # Projected area times diameter is 3/2 times the sphere volume.
        weight = 1.5*grid.area[:, None]*mass[i]/grid.fraction[i]
        return (weight[..., None]*ray).sum((0, 1))

    for i in range(n):
        # Far-side emission traverses both halves of every inner layer.
        outward = path[i]*(1.+trans[i]*inner)
        local_path = 2.*own[i]+path[i]**2*inner
        grain[i, i] = average(i, local_path)*dust[i]
        if local:
            # Own dust + photons leaving i, including those absorbed farther in.
            loss = (2.-(1.-trans[i])*inner)*path[i] + dust[i]*local_path
        pair[i, i] = jnp.zeros_like(depth[i])
        inner = inner*trans[i]**2
        for j in range(i+1, n):
            # Reversing the ray gives the same path between the two layers.
            link = outward*path[j]
            for a, b in ((i, j), (j, i)):
                grain[a, b] = average(a, link)*dust[b]
                pair[a, b] = average(a, link*phi[b, :, None])
            outward = outward*trans[j]
        beta.append(average(i, loss if local else outward))

    def matrix(q):
        return jnp.stack([jnp.stack([q[i, j] for j in range(n)]) for i in range(n)])

    return jnp.stack(beta), matrix(grain), matrix(pair)
