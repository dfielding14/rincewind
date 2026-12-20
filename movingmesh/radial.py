"""Spherical ALE finite volumes. Each shell stores M, Mv, E + M Phi and wind mass."""

import jax.numpy as jnp

from .physics import GAMMA, potential
from .riemann import conserved, hllc, primitive


def volumes(x):
    a, b = x[:-1], x[1:]
    return (4 * jnp.pi / 3) * (b - a) * (a*a + a*b + b*b)


def centers(x):
    a, b = x[:-1], x[1:]
    return .75 * (a+b) * (a*a + b*b) / (a*a + a*b + b*b)


def primitives(U, x, vc):
    u = U / volumes(x)[:, None]
    phi = potential(centers(x), vc, x[-1])
    gas = u[:, :3].at[:, 2].add(-u[:, 0] * phi)
    return jnp.column_stack((primitive(gas, GAMMA), u[:, 3] / u[:, 0]))


def parabolic(q, x, r, offset):
    """Fit each quadratic to three spherical shell averages of conserved gas."""
    h = .5*jnp.diff(x)
    m = x[:-1]+h
    variance = h**2*(m**2/3+h**2/5)/(m**2+h**2/3) - (r-m)**2
    gas = jnp.column_stack((conserved(q[:, :3], GAMMA), q[:, 0]*q[:, 3]))
    dr = jnp.diff(r)
    dg = jnp.diff(gas, axis=0)
    left = ((dg + offset[2, 1:, None]*gas[1:])/dr[:, None])[:-1]
    right = ((dg - offset[3, :-1, None]*gas[:-1])/dr[:, None])[1:]
    # The difference quotient of a + b*(r-rc) + c*((r-rc)^2-variance)
    # is b + c*lever, with the adjacent shell's variance included.
    shift = jnp.diff(variance)/dr
    lm, lp = (shift-dr)[:-1, None], (shift+dr)[1:, None]
    c = (right-left)/(lp-lm)
    b = left-c*lm

    def face(edge, equilibrium):
        d = (edge-r)[1:-1, None]
        delta = b*d + c*(d**2-variance[1:-1, None])
        u = (1+equilibrium[:, None])*gas + jnp.pad(delta, ((1, 1), (0, 0)))
        u = jnp.where(u[:, :1] > 0., u, gas)
        return jnp.column_stack((primitive(u[:, :3], GAMMA), u[:, 3]/u[:, 0]))

    return face(x[:-1], offset[0]), face(x[1:], offset[1])


def reconstruct(q, x, r, offset, reconstruction):
    """Limit perturbations from local isothermal balance in primitive variables."""
    dl, dr, prev, nxt = offset[:, :, None] * (q * jnp.array([1., 0., 1., 0.]))
    dq, dx = jnp.diff(q, axis=0), jnp.diff(r)[:, None]
    a = ((dq + prev[1:]) / dx)[:-1]
    b = ((dq - nxt[:-1]) / dx)[1:]
    slope = .5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))
    lo = q + dl + slope * (x[:-1] - r)[:, None]
    hi = q + dr + slope * (x[1:] - r)[:, None]
    if reconstruction == "ppm":
        lower, upper = parabolic(q, x, r, offset)
        # Fall back to limited PLM where the parabola creates a new extremum.
        a = jnp.pad(dq+prev[1:], ((1, 0), (0, 0)))
        b = jnp.pad(dq-nxt[:-1], ((0, 1), (0, 0)))
        dlq, drq = q+dl-lower, upper-(q+dr)
        # Bound both face deviations relative to the cell mean, especially
        # for nearly pure tracer cells beside the dense swept-up shell.
        monotone = ((dlq*drq >= 0) & (dlq*(a-dlq) >= 0) & (drq*(b-drq) >= 0)
                    & (abs(dlq) <= 2*abs(drq)) & (abs(drq) <= 2*abs(dlq)))
        lo, hi = jnp.where(monotone, lower, lo), jnp.where(monotone, upper, hi)
        slope = ((hi-dr)-(lo-dl))/jnp.diff(x)[:, None]
    good = jnp.all(jnp.minimum(lo, hi)[:, ::2] > 0., axis=1)
    lo, hi = jnp.where(good[:, None], lo, q+dl), jnp.where(good[:, None], hi, q+dr)
    return lo, hi, jnp.where(good, slope[:, 2], 0.)


def rate(q, x, area, w, vc, reservoir, reconstruction="plm"):
    """Fluxes and geometric sources on a spherical moving mesh."""
    r = centers(x)
    phi = potential(r, vc, x[-1])
    face_phi = potential(x, vc, x[-1])
    # Subtract the local isothermal equilibrium when limiting in the halo.
    dphi = jnp.stack((face_phi[:-1]-phi, face_phi[1:]-phi,
                      jnp.r_[0., -jnp.diff(phi)], jnp.r_[jnp.diff(phi), 0.]))
    depth = -dphi * (q[:, 0] / q[:, 2])
    resolved = jnp.max(abs(depth), axis=0) <= 1.
    offset = jnp.expm1(jnp.where(resolved, depth, 0.))
    lo, hi, dp = reconstruct(q, x, r, offset, reconstruction)
    left = jnp.vstack((lo[0]*jnp.array([1., -1., 1., 1.]), hi))
    right = jnp.vstack((lo, hi[-1]))
    flux = hllc(left[:, :3], right[:, :3], jnp.ones(1), w, GAMMA)
    if reservoir is not None:
        # Prescribe inflow mass and entropy. The interior supplies the pressure.
        rho, speed, p = reservoir
        pressure = hi[-1, 2]
        density = rho * (pressure/p)**(1/GAMMA)
        mass = rho * speed
        v = mass/density
        energy = mass * (.5*v*v + GAMMA/(GAMMA-1)*pressure/density)
        flux = flux.at[-1].set(jnp.array([mass, mass*v+pressure, energy]))
        right = right.at[-1, 3].set(0.)
    flux = flux.at[:, 2].add(flux[:, 0] * face_phi)
    fraction = jnp.where(flux[:, 0] >= 0., left[:, 3], right[:, 3])
    F = area[:, None] * jnp.column_stack((flux, flux[:, 0]*fraction))
    # Integral of 8 pi r P - 4 pi r rho vc^2. Use the direct force for cold,
    # unresolved scale heights and the equilibrium pressure difference elsewhere.
    moment = 2 * volumes(x) - r * jnp.diff(4 * jnp.pi * x**2)
    force = area[1:] * (q[:, 2]+offset[1]*q[:, 2]) - area[:-1] * (q[:, 2]+offset[0]*q[:, 2])
    force += moment * dp
    force -= jnp.where(resolved, 0., .5*vc**2*q[:, 0]*jnp.diff(area))
    rhs = (F[:-1]-F[1:]).at[:, 1].add(force)
    return rhs, F[-1]-F[0], force.sum()
