"""Pressureless clouds on the same moving cells as the hot gas."""

from collections import namedtuple

import jax
import jax.numpy as jnp

from .physics import potential
from .radial import centers, volumes


TransportResult = namedtuple("TransportResult", "C outward force merged gravity_error ok")


def velocity(C):
    """Mean radial speed, including empty shells."""
    mass, p = C[..., 0], C[..., 1]
    return jnp.where(mass > 0., p, 0.) / jnp.where(mass > 0., mass, 1.)


def _acceleration(r, gravity):
    vc, rt = gravity
    return -vc**2 * jnp.minimum(1., rt/r) / r


def wave_limit(C, x, w, gravity, cfl, vsrc, *, geometry=None):
    """Limit travel relative to both faces, including a half-step gravity kick."""
    if C.ndim == 3:
        return jax.vmap(lambda c: wave_limit(c, x, w, gravity, cfl, vsrc, geometry=geometry))(C).min()
    v = velocity(C)
    speed = jnp.maximum(abs(v-w[:-1]), abs(v-w[1:]))
    injected = jnp.maximum(abs(vsrc-w[0]), abs(vsrc-w[1]))
    speed = speed.at[0].max(jnp.where(vsrc > 0., injected, 0.))
    active = (C[:, 0] > 0.).at[0].set((C[0, 0] > 0.) | (vsrc > 0.))
    area = 4*jnp.pi*x**2 if geometry is None else geometry.area(x, jnp)
    # Either face can be the larger one in a contracting tube.
    distance = cfl*volumes(x, geometry)/jnp.maximum(area[:-1], area[1:])
    g = -_acceleration(centers(x, geometry), gravity)
    signal = speed + jnp.sqrt(speed**2 + 2*g*distance)
    return jnp.min(jnp.where(active & (signal > 0.), 2*distance/signal, jnp.inf))


def transport_step(C, x, xn, dt, src, gravity, hc, sink, *, geometry=None):
    """Advance M, Mv, M(v²/2 + hc + Phi), wind mass and cloud count.

    The source has the same energy closure at the midpoint mesh. Two gravity
    half-kicks bracket first-order upwind transport with SSPRK2. A fixed
    inner wall reflects incident streams unless the sink is open. Neither
    open boundary supplies clouds. Outward flux and force are time integrals.

    Energy is reconstructed from mass and momentum. Merged is the kinetic
    energy lost to averaging, and gravity_error is the excess of available
    gravitational work over the kinetic energy imparted by the kicks.
    """
    if C.ndim == 3:
        # Classes can pass through each other. Average streams only within each class.
        r = jax.vmap(lambda c, s: transport_step(c, x, xn, dt, s, gravity, hc, sink, geometry=geometry))(C, src)
        return TransportResult(r.C, r.outward.sum(0), r.force.sum(), r.merged.sum(0),
                               r.gravity_error.sum(0), r.ok.all())
    r, rn = centers(x, geometry), centers(xn, geometry)
    phi, phin = potential(r, *gravity), potential(rn, *gravity)
    phis = potential(centers(.5*(x+xn), geometry), *gravity)
    # area * dx is exactly the volume swept by each moving face.
    area = (4*jnp.pi/3)*(x*x + x*xn + xn*xn) if geometry is None else geometry.mean_area(x, xn, jnp)
    dx = xn-x
    source = dt*src
    vs = velocity(src)

    def kick(state, radius):
        dv = .5*dt*_acceleration(radius, gravity)
        impulse = state[:, 0]*dv
        work = impulse*(velocity(state) + .5*dv)
        return state.at[:, 1].add(impulse), impulse.sum(), work

    def stage(state, edges):
        v = velocity(state)
        vol = volumes(edges, geometry)
        lo = area[:-1]*jnp.maximum(dx[:-1]-dt*v, 0.)/vol
        hi = area[1:]*jnp.maximum(dt*v-dx[1:], 0.)/vol
        stay = 1.-(lo+hi)
        ok = jnp.all((stay >= 0.) | (state[:, 0] == 0.))
        # Both donors can cross the same face. Keep their momenta distinct
        # until averaging all incoming and retained streams in each shell.
        left, right = lo[:, None]*state, hi[:, None]*state
        wall = jnp.where(sink, 0., left[0])
        recv_lo = jnp.vstack((wall.at[1].set(-wall[1]), right[:-1]))
        recv_hi = jnp.vstack((left[1:], jnp.zeros_like(wall)))
        keep = stay[:, None]*state
        new = keep + recv_lo + recv_hi + source
        mean = velocity(new)
        loss = .5*(keep[:, 0]*(v-mean)**2 + source[:, 0]*(vs-mean)**2
                   + recv_lo[:, 0]*(jnp.r_[-v[0], v[:-1]]-mean)**2
                   + recv_hi[:, 0]*(jnp.r_[v[1:], 0.]-mean)**2)

        face = potential(edges, *gravity)
        # Incoming potential energy in excess of that assigned at the
        # final centroid. This form avoids subtracting two large energies.
        binding = ((recv_lo[:, 0]-left[:, 0])*(face[:-1]-phin)
                   + (recv_hi[:, 0]-right[:, 0])*(face[1:]-phin))
        inner, outer = left[0]-wall, right[-1]
        energy = (inner[0]*(.5*v[0]**2 + hc + face[0])
                  + outer[0]*(.5*v[-1]**2 + hc + face[-1]))
        outward = (inner+outer).at[2].set(energy)
        return new, outward, -2*wall[1], loss, binding, ok

    start, impulse1, work1 = kick(C, r)
    pred, out1, wall1, loss1, bind1, ok1 = stage(start, x)
    end, out2, wall2, loss2, bind2, ok2 = stage(pred, xn)
    avg = .5*(start+end)
    mean = velocity(avg)
    # The RK convex combination itself averages two different velocities.
    merged = (.5*(loss1+loss2) + .25*(start[:, 0]*(velocity(start)-mean)**2
                                     + end[:, 0]*(velocity(end)-mean)**2))
    final, impulse2, work2 = kick(avg, rn)
    final = final.at[:, 2].set(final[:, 0]*(.5*velocity(final)**2 + hc + phin))
    error = (C[:, 0]*(phi-phin) + source[:, 0]*(phis-phin)
             + .5*(bind1+bind2) - work1 - work2)
    impulse = impulse1 + impulse2 + .5*(wall1+wall2)
    ok = ok1 & ok2 & jnp.all(jnp.diff(xn) > 0.) & jnp.all(jnp.isfinite(final))
    return TransportResult(final, .5*(out1+out2), impulse, merged, error, ok)
