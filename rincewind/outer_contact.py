"""An optional ALE fit to the outer material contact of a detached cold shell."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import radial
from .physics import COLD, GAMMA, potential


class Fit(NamedTuple):
    target: jax.Array
    face: jax.Array
    speed: jax.Array
    weight: jax.Array

    def velocity(self, original):
        return original+self.weight*(self.speed-original[self.face])


def _speed(x, q, face, gravity, geometry):
    """Contact speed from precisely the hydro reconstruction on this stencil."""
    states = jax.lax.dynamic_slice_in_dim(q, face-2, 4)
    edges = jax.lax.dynamic_slice_in_dim(x, face-2, 5)
    r = radial.centers(edges, geometry)
    offset, _, _ = radial.halo_offsets(states, potential(r, *gravity), potential(edges, *gravity))
    lo, hi, _ = radial.reconstruct(states, edges, r, offset)
    dl, vl, pl = hi[1, :3]
    dr, vr, pr = lo[2, :3]
    cl, cr = jnp.sqrt(GAMMA*pl/dl), jnp.sqrt(GAMMA*pr/dr)
    left, right = jnp.minimum(vl-cl, vr-cr), jnp.maximum(vl+cl, vr+cr)
    a, b = dl*(left-vl), dr*(right-vr)
    dv = (pr-pl-b*(vr-vl))/(a-b)
    speed = vl+dv
    valid = (left < speed) & (speed < right) & (pl+a*dv > 0.)
    return speed, valid


def propose(x, q, target, inner, outer, shocked, cutoff, gravity, ratio=10., *, geometry=None):
    """Fit a target grid and contact velocity. An invalid fit is the identity.

    Look for a dense band in swept-up gas with hot compressed gas outside
    it. Test pressure balance away from the interface, since the last cold
    cell can exhibit a large pressure deficit from cooling. Keep both the
    tracer anchor and the outermost swept face unmodified.
    """
    n, k = len(q), len(q)//2
    b = jnp.clip(outer, 2, n-3)
    rho, v, p, wind = q.T
    cold, hot = b-2, b+1
    Th = p[hot]/rho[hot]
    same = ((wind[k-1] >= .5) & (wind[k] < .5) & (wind[cold] < .5)
            & (wind[b-1] < .5) & (wind[b] < .5) & (wind[hot] < .5))
    valid = (outer == b) & (outer-inner >= 4) & (outer >= k+4) & (outer+5 < shocked) & same
    valid &= (rho[cold] > ratio*rho[hot]) & (Th > ratio*cutoff) & (p[b]/rho[b] >= COLD*cutoff)
    valid &= (p[cold] > .5*p[hot]) & (p[cold] < 2*p[hot])
    valid &= abs(v[cold]-v[hot]) < .25*jnp.sqrt(GAMMA*Th)

    # The first warm cell can still lie on the dense side of the contact.
    # Follow the larger density drop in log space across b or b+1.
    b = b + (rho[b]**2 > rho[b-1]*rho[b+1])
    speed, resolved = _speed(x, q, b, gravity, geometry)
    wing = jnp.maximum(1, jnp.minimum(jnp.maximum(2*(b-k), 16), shocked-b-1))
    i = jnp.arange(n+1)
    up = jnp.clip((i-k)/jnp.maximum(b-k, 1), 0., 1.)
    down = jnp.clip((b+wing-i)/wing, 0., 1.)
    weight = up*down*down*(3.-2.*down)
    desired = target+weight*(x[b]-target[b])
    # The tracer can catch up with the contact, especially with scalar
    # entrainment. Ordered targets alone allow a cell to collapse and
    # stall the CFL step. Let the ordinary mesh reopen the interval.
    dx = jnp.diff(target)
    touched = (weight[1:] > 0.) | (weight[:-1] > 0.)
    valid &= resolved & jnp.all(jnp.diff(desired) > .1*dx)
    valid &= jnp.all(~touched | (jnp.diff(x) > .1*dx))
    return Fit(jnp.where(valid, desired, target), b, jnp.where(valid, speed, 0.),
               jnp.where(valid, weight, 0.))
