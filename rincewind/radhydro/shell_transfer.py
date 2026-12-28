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
    inverse = 1./jnp.where(small, 1., t)
    incoming = (1.-trans)*inverse
    local = jnp.where(small, .5-t*(1/6-t*(1/24-t/120)), (1.-incoming)*inverse)
    return trans, jnp.where(small, 1.-t*local, incoming), local


def transfer(grid, depth, dust, width, order=16, *, local=False):
    """Return escape, dust absorption and off-diagonal line coupling.

    Supply layers.geometry, local diameter depths [shell, transition] and
    rms speeds [shell]. Dust and coupling are indexed by emitter, receiver,
    transition. Multiply coupling by receiver depth for signed absorption.
    With local=True, return one minus self absorption in place of escape.
    """
    phi, mass = doppler(width, order)
    tau = depth[:, None, :]*phi[..., None]+dust[:, None, :]
    n = len(width)
    rays = len(grid.area)//n

    def segment(i, length):
        ds = length[:, None, None]
        trans, path, own = _segment(ds*tau[i])
        return trans, ds*path, ds**2*own

    def average(i, ray):
        # Projected area times diameter is 3/2 times the sphere volume.
        weight = 1.5*grid.area[:len(ray), None]*mass[i]/grid.fraction[i]
        return (weight[..., None]*ray).sum((0, 1))

    half = [segment(i, grid.length[i, :i*rays]) for i in range(n)]
    beta, path, pair = [], {}, {}
    weight = grid.fraction*width
    inner = 1.
    for i, (t, h, p) in enumerate(half):
        # Inner rays cross i twice, separated by the inner layers. Rays
        # in annulus i cross one continuous segment. Outer rays miss i.
        T, H, P = segment(i, 2.*grid.length[i, i*rays:(i+1)*rays])
        outward = jnp.concatenate((h*(1.+inner*t), H))
        own = jnp.concatenate((2.*p+h**2*inner, P))
        path[i, i] = average(i, own)
        if local:
            # Own dust + photons leaving i, including those absorbed farther in.
            loss = jnp.concatenate((h*(2.-(1.-t)*inner), H)) + dust[i]*own
        pair[i, i] = jnp.zeros_like(depth[i])
        inner = jnp.concatenate((inner*t**2, T))
        for j in range(i+1, n):
            trans, incoming, _ = half[j]
            link = outward*incoming[:len(outward)]
            path[i, j], path[j, i] = average(i, link), average(j, link)
            # The line integral contains both profiles. Reversing the
            # ray only changes the emitting volume and profile normalization.
            pair[i, j] = average(i, link*phi[j, :, None])
            pair[j, i] = pair[i, j]*weight[i]/weight[j]
            outward *= trans[:len(outward)]
        beta.append(average(i, loss if local else outward))

    def matrix(q):
        return jnp.stack([jnp.stack([q[i, j] for j in range(n)]) for i in range(n)])

    return jnp.stack(beta), matrix(path)*dust, matrix(pair)
