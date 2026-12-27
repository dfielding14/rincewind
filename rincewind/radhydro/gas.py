"""Euler flow and advected ionic fractions in spherical shells or tubes (cgs)."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import radial
from ..geometry import Flared, Fluted, Tabulated
from ..physics import GAMMA
from ..riemann import primitive


class Grid(NamedTuple):
    edge: np.ndarray
    center: np.ndarray
    area: np.ndarray
    volume: np.ndarray
    phi: np.ndarray
    face_phi: np.ndarray
    source: np.ndarray
    moment: np.ndarray | None = None


def tube_cells(x, geometry, xp):
    """Area, volume, centroid and first moment of the wall force."""
    a = geometry.area(x, xp)
    v, first, _ = geometry.moments(x[:-1], x[1:], xp)
    r = first/v
    # Integrate (x-r) dA by parts, including cells spanning a throat.
    moment = (x[1:]-r)*a[1:] + (r-x[:-1])*a[:-1] - v
    return a, v, r, moment


def grid(edges, radius, potential=None, *, geometry=None):
    """A volume-filling source of radius R, normalized on the modeled gas."""
    x = np.asarray(edges, float)
    if (x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all()
            or not np.all(np.diff(x) > 0) or not 0 <= x[0] < radius <= x[-1]):
        raise ValueError("Need increasing shell radii [cm] bracketing the source")
    moment = None
    if geometry is None:
        r = np.asarray(radial.centers(x))
        a, v = 4*np.pi*x**2, np.asarray(radial.volumes(x))
    else:
        if not isinstance(geometry, (Flared, Fluted, Tabulated)) or geometry.R != radius:
            raise ValueError("Use a Flared, Fluted or Tabulated geometry with R equal to radius")
        a, v, r, moment = tube_cells(x, geometry, np)
    # All supported tubes have A proportional to r² inside the source.
    source = np.diff(np.minimum(x/radius, 1.)**3)

    def phi(r):
        y = np.zeros_like(r) if potential is None else np.asarray(potential(r), float)
        if y.shape != r.shape or not np.isfinite(y).all():
            raise ValueError("Need finite potential [erg/g] at the centers and faces")
        return y

    return Grid(x, r, a, v, phi(r), phi(x), source/source.sum(), moment)


def primitive_gas(g, U):
    """Density, velocity, pressure, wind mass fraction from shell integrals."""
    u = U / g.volume[:, None]
    state = u[:, :3].at[:, 2].add(-u[:, 0]*g.phi)
    return jnp.column_stack((primitive(state, GAMMA), u[:, 3]/u[:, 0]))


def reconstruct(g, U):
    """Face states and integrated pressure force."""
    q = primitive_gas(g, U)
    offset, dphi, balanced = radial.halo_offsets(q, g.phi, g.face_phi)
    left, right, dp = radial.reconstruct(q, g.edge, g.center, offset)
    # The integrated pressure force includes the first moment of the slope.
    # For hydrostatic cells the face offsets already include gravity.
    force = (g.area[1:]*(q[:, 2]+offset[1, :, 2])
             - g.area[:-1]*(q[:, 2]+offset[0, :, 2]))
    moment = 2*g.volume-g.center*jnp.diff(g.area) if g.moment is None else g.moment
    force += dp*moment
    return left, right, force, q, dphi, balanced


def fluxes(g, U):
    left, right, force, q, dphi, balanced = reconstruct(g, U)
    F = radial.face_fluxes(left, right, g.area, jnp.zeros_like(g.area),
                           g.face_phi, None)
    gravity = -U[:, 0]*jnp.diff(g.face_phi)/jnp.diff(g.edge)
    # In a fast, cooling wind even a small gravity work error can consume
    # all the heat. Use the actual flux of potential energy where both
    # faces pass gas in the direction of the supersonic cell velocity.
    v = q[:, 1]
    fast = ((q[:, 0]*v*v > GAMMA*q[:, 2])
            & (F[:-1, 0]*v > 0.) & (F[1:, 0]*v > 0.))
    work = F[:-1, 0]*dphi[0] - F[1:, 0]*dphi[1]
    gravity = jnp.where(fast, work/jnp.where(fast, v, 1.), gravity)
    force += jnp.where(balanced, 0., gravity)
    return F, force


def advect(g, net, ions, mass, flow, dt):
    """Reconstruct fractions at faces, normalizing each element separately."""
    x = ions/mass[:, None]
    gradient = jnp.diff(x, axis=0)/jnp.diff(g.center)[:, None]
    a, b = gradient[:-1], gradient[1:]
    slope = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))

    def extrapolate(r):
        y = jnp.maximum(x+(r-g.center)[:, None]*slope, 0.)
        return y / (y @ net.members)[:, net.element]

    lo, hi = extrapolate(g.edge[:-1]), extrapolate(g.edge[1:])
    removed = dt*(hi*jnp.maximum(flow[1:, None], 0.)
                  - lo*jnp.minimum(flow[:-1, None], 0.))
    # Fall back locally if this stage would exhaust an ion's inventory.
    safe = jnp.all(removed <= ions, axis=1, keepdims=True)
    lo, hi = jnp.where(safe, lo, x), jnp.where(safe, hi, x)
    donor = jnp.where(flow[:, None] > 0., jnp.vstack((lo[0], hi)),
                       jnp.vstack((lo, hi[-1])))
    return donor*flow[:, None]


def step(grid, net, U, ions, dt, mass_rate, power, injected, comoving, move=None):
    """Two Runge–Kutta stages; charge states use the actual hydro mass flux.

    Ions hold shell mass times fraction within each element. The fifth
    budget entry tracks advected ionization potential energy. Inject mass
    at rest or comoving with the gas. 'power' specifies thermal injection.
    """
    def stage(g, u, populations, original=None):
        if move is None:
            h, valid = g, True
            F, force = fluxes(g, u)
        else:
            h, F, force, valid = move(g, u, dt, original)
        source = g.source[:, None] * jnp.array([mass_rate, 0., power, mass_rate])
        source = source.at[:, 2].add(source[:, 0]*g.phi)
        J = advect(g, net, populations, u[:, 0], F[:, 0], dt)
        mix = populations/u[:, :1] if injected is None else injected
        j = source[:, :1]*mix
        s = source.at[:, 1].add(force)
        boost = jnp.zeros(2)
        if comoving:
            velocity = u[:, 1]/u[:, 0]
            momentum = source[:, 0]*velocity
            kinetic = .5*momentum*velocity
            boost = jnp.stack((momentum.sum(), kinetic.sum()))
            s = s.at[:, 1].add(momentum).at[:, 2].add(kinetic)
        added = jnp.append(s.sum(axis=0), j.sum(axis=0) @ net.binding)
        escaped = jnp.append(F[-1]-F[0], (J[-1]-J[0]) @ net.binding)
        return (h, valid, u + dt*(F[:-1]-F[1:]+s),
                populations + dt*(J[:-1]-J[1:]+j), added, escaped, boost)

    g, first, a, x, src, out, boost = stage(grid, U, ions)
    h, second, b, y, src2, out2, boost2 = stage(g, a, x, grid)
    return (h, first & second, .5*(U+b), .5*(ions+y),
            .5*dt*(src+src2), .5*dt*(out+out2), .5*dt*(boost+boost2))
