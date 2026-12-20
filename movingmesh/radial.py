"""Spherical ALE finite volumes. Each shell stores M, Mv, E + M Phi and wind mass."""

import jax.numpy as jnp

from .physics import GAMMA, potential
from .riemann import hllc, primitive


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


def reconstruct(q, x, r, offset):
    """Limit perturbations from local isothermal balance in primitive variables."""
    dl, dr, prev, nxt = offset[:, :, None] * (q * jnp.array([1., 0., 1., 0.]))
    dq, dx = jnp.diff(q, axis=0), jnp.diff(r)[:, None]
    a = ((dq + prev[1:]) / dx)[:-1]
    b = ((dq - nxt[:-1]) / dx)[1:]
    slope = .5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))
    # At a cold shock the extrapolated velocity can carry away more kinetic
    # energy relative to the cell than its internal energy can supply.
    max_dv = jnp.sqrt(2*q[:, 2]/((GAMMA-1)*q[:, 0]))
    bound = max_dv / jnp.maximum(r-x[:-1], x[1:]-r)
    slope = slope.at[:, 1].set(jnp.clip(slope[:, 1], -bound, bound))
    lo = q + dl + slope * (x[:-1] - r)[:, None]
    hi = q + dr + slope * (x[1:] - r)[:, None]
    good = jnp.all(jnp.minimum(lo, hi)[:, ::2] > 0., axis=1)
    lo, hi = jnp.where(good[:, None], lo, q+dl), jnp.where(good[:, None], hi, q+dr)
    return lo, hi, jnp.where(good, slope[:, 2], 0.)


def rate(q, x, area, w, vc, reservoir, *, resolved_flux=False):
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
    lo, hi, dp = reconstruct(q, x, r, offset)
    left = jnp.vstack((lo[0]*jnp.array([1., -1., 1., 1.]), hi))
    right = jnp.vstack((lo, hi[-1]))
    flux = hllc(left[:, :3], right[:, :3], w, GAMMA)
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
    if resolved_flux:
        return rhs, F, force
    return rhs, F[-1]-F[0], force.sum()
