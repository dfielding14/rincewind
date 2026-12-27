"""Optional ALE fits to the material contacts of a detached cold shell."""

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

    def selected(self):
        return jnp.where(self.weight[self.face] > 0., self.face, -1)

    def velocity(self, original):
        return original+self.weight*(self.speed-original[self.face])


def contact_speed(l, r):
    """HLLC contact speed and validity for one or many reconstructed pairs."""
    dl, vl, pl = l.T
    dr, vr, pr = r.T
    cl, cr = jnp.sqrt(GAMMA*pl/dl), jnp.sqrt(GAMMA*pr/dr)
    left, right = jnp.minimum(vl-cl, vr-cr), jnp.maximum(vl+cl, vr+cr)
    a, b = dl*(left-vl), dr*(right-vr)
    dv = (pr-pl-b*(vr-vl))/(a-b)
    speed = vl+dv
    valid = (left < speed) & (speed < right) & (pl+a*dv > 0.)
    return speed, valid


def _speed(x, q, face, gravity, geometry=None):
    """Contact speed from precisely the hydro reconstruction on this stencil."""
    states = jax.lax.dynamic_slice_in_dim(q, face-2, 4)
    edges = jax.lax.dynamic_slice_in_dim(x, face-2, 5)
    r = radial.centers(edges, geometry)
    offset, _, _ = radial.halo_offsets(states, potential(r, *gravity), potential(edges, *gravity))
    lo, hi, _ = radial.reconstruct(states, edges, r, offset)
    return contact_speed(hi[1, :3], lo[2, :3])


def _fit(x, target, base, face, speed, weight, valid):
    """Pin one target position. Release before small cells stall the CFL step."""
    desired = base + weight*(x[face]-base[face])
    minimum = .1*jnp.diff(target)
    touched = (weight[:-1] > 0.) | (weight[1:] > 0.)
    valid &= jnp.all(jnp.diff(desired) > minimum)
    valid &= jnp.all(~touched | (jnp.diff(x) > minimum))
    return Fit(jnp.where(valid, desired, base), face, jnp.where(valid, speed, 0.),
               jnp.where(valid, weight, 0.))


def propose(x, q, target, inner, outer, shocked, cutoff, gravity, ratio=10., *,
            geometry=None, by_radius=False, pturb=0.):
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
    T = (p-pturb)/rho
    same = ((wind[k-1] >= .5) & (wind[k] < .5) & (wind[cold] < .5)
            & (wind[b-1] < .5) & (wind[b] < .5) & (wind[hot] < .5))
    valid = (outer == b) & (outer-inner >= 4) & (outer >= k+4) & (outer+5 < shocked) & same
    valid &= (rho[cold] > ratio*rho[hot]) & (T[hot] > ratio*cutoff) & (T[b] >= COLD*cutoff)
    valid &= (p[cold] > .5*p[hot]) & (p[cold] < 2*p[hot])
    valid &= abs(v[cold]-v[hot]) < .25*jnp.sqrt(GAMMA*(p[hot]/rho[hot]))

    # The first warm cell can still lie on the dense side of the contact.
    # Follow the larger density drop in log space across b or b+1.
    b = b + (rho[b]**2 > rho[b-1]*rho[b+1])
    speed, resolved = _speed(x, q, b, gravity, geometry)
    wing = jnp.maximum(1, jnp.minimum(jnp.maximum(2*(b-k), 16), shocked-b-1))
    i = jnp.arange(n+1)
    up = jnp.clip((i-k)/jnp.maximum(b-k, 1), 0., 1.)
    if by_radius:
        # Scale the requested widths proportionally on the graded mesh.
        up = jnp.clip((target-target[k])/jnp.maximum(target[b]-target[k], 1.e-30), 0., 1.)
    down = jnp.clip((b+wing-i)/wing, 0., 1.)
    weight = up*down*down*(3.-2.*down)
    return _fit(x, target, target, b, speed, weight, valid & resolved)


def propose_inner(x, q, target, outer_fit, inner, cutoff, gravity, *, outer, shocked, ratio=10., pturb=0.):
    """Follow the wind side of a detached shell, even if the far side cools.

    The two contacts share the same tracer and shell. Test the hot gas
    on each side independently. A failed inner fit keeps the outer grid.
    """
    n, k = len(q), len(q)//2
    a = jnp.clip(inner, 3, n-2)
    b = outer_fit.face
    rho, v, p, wind = q.T
    hot, cold = a-2, a+1
    T = (p-pturb)/rho
    same = (wind[k-1] >= .5) & (wind[k] < .5) & (wind[cold] < .5)
    valid = (inner == a) & (outer-inner >= 4) & (outer+5 < shocked) & same
    valid &= (rho[cold] > ratio*rho[hot]) & (T[hot] > ratio*cutoff) & (T[a-1] >= COLD*cutoff)
    valid &= (p[cold] > .5*p[hot]) & (p[cold] < 2*p[hot])
    valid &= abs(v[cold]-v[hot]) < .25*jnp.sqrt(GAMMA*(p[hot]/rho[hot]))

    # Follow the larger log-density rise on the wind side of the band.
    a = a - (rho[a-1]**2 > rho[a-2]*rho[a])
    speed, resolved = _speed(x, q, a, gravity)
    valid &= (a > k) & resolved & (rho[a] > rho[a-1])
    valid &= (p[a] > .5*p[a-1]) & (p[a] < 2*p[a-1])
    valid &= abs(v[a]-v[a-1]) < .25*jnp.sqrt(GAMMA*p[a-1]/rho[a-1])

    # The correction tapers to zero at the tracer and the candidate outer
    # face. Use requested radii so even narrow cells retain their grading.
    up = jnp.clip((target-target[k])/jnp.maximum(target[a]-target[k], 1.e-30), 0., 1.)
    down = jnp.clip((target[b]-target)/jnp.maximum(target[b]-target[a], 1.e-30), 0., 1.)
    return _fit(x, target, outer_fit.target, a, speed, up*down, valid)


def stage_motion(x, q, w, faces, gravity):
    """Move each selected face with the gas in this RK stage."""
    idx = jnp.clip(faces, 2, len(q)-2)
    speed, valid = jax.vmap(lambda f: _speed(x, q, f, gravity))(idx)
    # Release the correction if a fast wave changed the contact speed.
    rho, _, p, _ = q.T
    cold = jnp.minimum(p[idx]/rho[idx], p[idx-1]/rho[idx-1])
    valid &= (faces == idx) & (abs(speed-w[idx]) < .25*jnp.sqrt(GAMMA*cold))
    velocity = jnp.where(valid, speed, w[idx])
    return w.at[idx].set(velocity), velocity-w[idx]


def swept_edges(xn, faces, volume):
    """Adjust the trial radii by the extra volume swept at selected faces."""
    r = xn[faces]
    # Solve 4 pi (r_new^3 - r^3)/3 = volume. Factor the difference
    # of cubes to retain precision for small changes in the radius.
    d = 3*volume/(4*jnp.pi*r*r)
    ratio = jnp.cbrt(1.+d/r)
    return xn.at[faces].add(d/(ratio*ratio+ratio+1.))
