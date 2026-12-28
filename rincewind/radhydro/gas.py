"""Euler flow and advected ionic fractions in spherical shells or tubes (cgs)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import radial
from ..geometry import Flared, Fluted, Tabulated
from ..physics import GAMMA
from ..riemann import primitive
from . import occupied, stress
from .disk import Disk


class Grid(NamedTuple):
    edge: np.ndarray
    center: np.ndarray
    area: np.ndarray
    volume: np.ndarray
    phi: np.ndarray
    face_phi: np.ndarray
    source: np.ndarray
    moment: np.ndarray | None = None
    midplane: float | None = None   # area of a finite symmetry plane


class Reservoir(NamedTuple):
    """Accreting boundary states (rho, v, P) in cgs and outer ion fractions."""
    inner: np.ndarray
    outer: np.ndarray
    ions: np.ndarray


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
    if geometry is not None:
        if not isinstance(geometry, (Flared, Fluted, Tabulated, Disk)) or geometry.R != radius:
            raise ValueError("Use a Flared, Fluted, Tabulated or Disk geometry with R equal to radius")
        if isinstance(geometry, Disk) and x[0] != 0.:
            raise ValueError("Start the Disk grid at the midplane z = 0")

    def phi(r):
        y = np.zeros_like(r) if potential is None else np.asarray(potential(r), float)
        if y.shape != r.shape or not np.isfinite(y).all():
            raise ValueError("Need finite potential [erg/g] at the centers and faces")
        return y

    return cells(x, radius, geometry, phi, np)


def cells(x, radius, geometry, phi, xp):
    """Integrate the same source and wall force on fixed and moving grids."""
    moment = midplane = None
    if geometry is None:
        a = 4*np.pi*x**2 if xp is np else 4*jnp.pi*x*x
        v, r = xp.asarray(radial.volumes(x)), xp.asarray(radial.centers(x))
    else:
        a, v, r, moment = tube_cells(x, geometry, xp)
    if isinstance(geometry, Disk):
        midplane = a[0]
        source = geometry.source_moments(x[:-1], x[1:], xp)[0]
    else:
        source = xp.diff(xp.minimum(x/radius, 1.)**3)
    return Grid(x, r, a, v, phi(r), phi(x), source/source.sum(), moment, midplane)


def primitive_gas(g, U):
    """Density, velocity, pressure, wind mass fraction from shell integrals."""
    u = U / g.volume[:, None]
    state = u[:, :3].at[:, 2].add(-u[:, 0]*g.phi)
    return jnp.column_stack((primitive(state, GAMMA), u[:, 3]/u[:, 0]))


def sink_state(g, q, face):
    """Extrapolate supersonic accretion to the sink using local power laws."""
    # A flat extrapolation loses the geometric increase of rho |v| toward
    # a small sink. Limit the first log slope with the next, and keep the
    # same kinetic energy bound as the interior reconstruction.
    x = q[:3, :3]
    index = q[:3, 5] if q.shape[1] > 4 else GAMMA
    sound = jnp.sqrt(index*x[:, 2]/x[:, 0])
    fast = jnp.all(x[:2, 1] < -sound[:2]) & (x[2, 1] < 0.)
    y = jnp.where(fast, abs(x), 1.)
    r = g.center[:3]
    a, b = jnp.log(y[1:]/y[:-1])/jnp.log(r[1:]/r[:-1])[:, None]
    slope = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(abs(a), 2*abs(b))
    delta = slope*jnp.log(g.edge[0]/r[0])
    # Cap the extrapolated mass flux per unit area at twice the cell value.
    limit = .5*jnp.log(2.)
    sink = x[0]*jnp.exp(jnp.clip(delta, -limit, limit))
    dv = jnp.sqrt(2*x[0, 2]/((GAMMA-1)*x[0, 0]))
    sink = sink.at[1].set(jnp.clip(sink[1], x[0, 1]-dv, x[0, 1]+dv))
    return jnp.where(fast, sink, face)


def reconstruct(g, U, reservoir=None, H=None, tensor=None):
    """Face states and integrated pressure force in a cell."""
    q = primitive_gas(g, U)
    if tensor is not None:
        pressure, ratio, index = tensor
        q = q.at[:, 2].set(pressure)
    offset, dphi, balanced = radial.halo_offsets(q, g.phi, g.face_phi)
    if tensor is not None:
        q = jnp.column_stack((q, ratio, index))
        offset = jnp.pad(offset, ((0, 0), (0, 0), (0, 2)))
    if H is None:
        left, right, dp = radial.reconstruct(q, g.edge, g.center, offset)
    else:
        # Resolve smooth intrinsic density and advect occupied volumes
        # with the same piecewise-constant reconstruction as the streams.
        hot = 1.-occupied.BETA*H/(g.volume*q[:, 2])
        intrinsic = q.at[:, 0].divide(hot)
        background = offset.at[..., 0].divide(hot)
        left, right, dp = radial.reconstruct(intrinsic, g.edge, g.center, background)
        left = left.at[:, 0].multiply(hot)
        right = right.at[:, 0].multiply(hot)
    if reservoir is not None and len(q) >= 3:
        left = left.at[0, :3].set(sink_state(g, q, left[0, :3]))
    # The integrated pressure force includes the first moment of the slope.
    # For hydrostatic cells the face offsets already include gravity.
    force = (g.area[1:]*(q[:, 2]+offset[1, :, 2])
             - g.area[:-1]*(q[:, 2]+offset[0, :, 2]))
    moment = 2*g.volume-g.center*jnp.diff(g.area) if g.moment is None else g.moment
    force += dp*moment
    if tensor is not None:
        # The wall feels the transverse stress P_t = (3 P_trace - P_x)/2.
        dr = (right[:, 4]-left[:, 4])/jnp.diff(g.edge)
        force += 1.5*((ratio-1.)*(pressure*jnp.diff(g.area)+dp*moment)
                      +pressure*dr*moment)
    return left, right, force, q[:, :4], dphi, balanced


def face_fluxes(g, left, right, motion, reservoir):
    F = radial.face_fluxes(left, right, g.area, motion, g.face_phi, reservoir)
    if g.midplane is not None:
        # Mirror states meet at rest. Only the normal pressure crosses
        # the plane. Use the ideal-gas wave curves with the local index.
        rho, u, p = left[0, :3]
        gamma = left[0, 5] if left.shape[1] > 4 else GAMMA
        mach = u/jnp.sqrt(gamma*p/rho)
        rare = jnp.maximum(1.-.5*(gamma-1.)*mach, 0.)**(2*gamma/(gamma-1.))
        x = -.25*(gamma+1.)*mach
        shock = 1.-gamma*mach*(x+jnp.sqrt(1.+x*x))
        pressure = p*jnp.where(mach > 0., rare, shock)
        F = F.at[0].set(jnp.array([0., g.midplane*pressure, 0., 0.]))
    return F


def fluxes(g, U, reservoir=None, H=None, tensor=None):
    left, right, force, q, dphi, balanced = reconstruct(g, U, reservoir, H, tensor)
    F = face_fluxes(g, left, right, jnp.zeros_like(g.area), reservoir)
    gravity = -U[:, 0]*jnp.diff(g.face_phi)/jnp.diff(g.edge)
    # In a fast, cooling wind even a small gravity work error can consume
    # all the heat. Use the actual flux of potential energy where both
    # faces pass gas in the direction of the supersonic cell velocity.
    v = q[:, 1]
    index = GAMMA if tensor is None else tensor[2]
    fast = ((q[:, 0]*v*v > index*q[:, 2])
            & (F[:-1, 0]*v > 0.) & (F[1:, 0]*v > 0.))
    work = F[:-1, 0]*dphi[0] - F[1:, 0]*dphi[1]
    gravity = jnp.where(fast, work/jnp.where(fast, v, 1.), gravity)
    force += jnp.where(balanced, 0., gravity)
    return occupied.flux(g, H, left, right, F), force


def advect(g, net, ions, mass, flow, dt, reservoir=None, *, normalize=None):
    """Reconstruct fractions at faces, normalizing each element separately."""
    x = ions/mass[:, None]
    gradient = jnp.diff(x, axis=0)/jnp.diff(g.center)[:, None]
    a, b = gradient[:-1], gradient[1:]
    slope = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))

    def extrapolate(r):
        y = jnp.maximum(x+(r-g.center)[:, None]*slope, 0.)
        if normalize is not None:
            return normalize(y, x)
        return y / (y @ net.members)[:, net.element]

    lo, hi = extrapolate(g.edge[:-1]), extrapolate(g.edge[1:])
    removed = dt*(hi*jnp.maximum(flow[1:, None], 0.)
                  - lo*jnp.minimum(flow[:-1, None], 0.))
    # Fall back locally if this stage would exhaust an ion's inventory.
    safe = jnp.all(removed <= ions, axis=1, keepdims=True)
    lo, hi = jnp.where(safe, lo, x), jnp.where(safe, hi, x)
    outer = hi[-1] if reservoir is None else reservoir.ions
    donor = jnp.where(flow[:, None] > 0., jnp.vstack((lo[0], hi)),
                      jnp.vstack((lo, outer)))
    return donor*flow[:, None]


def step(grid, net, U, ions, dt, mass_rate, power, injected, comoving, move=None,
         reservoir=None, *, carriers=None, stages=False, tally=None, streams=None, wake=None):
    """Two Runge–Kutta stages; charge states use the actual hydro mass flux.

    Ions hold gram equivalents of the reference mixture. The fifth
    budget entry tracks advected ionization potential energy. Inject mass
    at rest or comoving with the gas. 'power' specifies thermal injection.
    With a reservoir or a disk, return separate signed exports at the inner and
    outer faces. By default return their sum. Optional carriers supply the
    flux and injection fractions of ions plus grains. Return the intermediate
    grid, gas and both mass fluxes when advecting additional invariants.
    If supplied, append the RK integral of tally(source, flux) for passives.
    With wake=(KL, axial_fraction), use directional pressures in both
    stages and append the new wake state and eddy exports to stages.
    An optional third wake entry carries the cascade stage fractions.
    """
    initial = None if wake is None else stress.tensor(grid, U, *wake[:2])
    labels = None if wake is None or len(wake) == 2 else wake[2]

    def stage(g, u, populations, original=None, previous=None):
        kw = {}
        if wake is not None:
            kl, axial = wake[:2] if original is None else previous[:2]
            kw["tensor"] = initial if original is None else stress.tensor(g, u, kl, axial)
        proxy = u
        if streams is not None:
            H = streams[0] if original is None else streams[1](g)
            proxy = u.at[:, 2].add(H)
            kw["H"] = H
        if move is None:
            h, valid = g, True
            F, force = fluxes(g, proxy, reservoir, **kw)
        else:
            h, F, force, valid = move(g, proxy, dt, original, **kw)
        eddies = None
        if wake is not None:
            ref, start = initial[0], None
            if original is not None:
                ref = previous[3]
                start = grid, U[:, 0]+dt*mass_rate*g.source, *wake[:2], initial[0]
            f = labels if original is None or labels is None else previous[4]
            F, eddies = stress.advect(g, u[:, 0], kl, axial, ref, h, F, dt, start,
                                      reservoir=reservoir is not None, stages=f, initial_stages=labels)
        source = g.source[:, None] * jnp.array([mass_rate, 0., power, mass_rate])
        source = source.at[:, 2].add(source[:, 0]*g.phi)
        if carriers is None:
            J = advect(g, net, populations, u[:, 0], F[:, 0], dt, reservoir)
            mix = populations/u[:, :1] if injected is None else injected
        else:
            J, mix = carriers(g, populations, u[:, 0], F[:, 0], dt)
        j = source[:, :1]*mix
        s = source.at[:, 1].add(force)
        boost = jnp.zeros(2)
        if comoving:
            velocity = u[:, 1]/u[:, 0]
            momentum = source[:, 0]*velocity
            kinetic = .5*momentum*velocity
            boost = jnp.stack((momentum.sum(), kinetic.sum()))
            s = s.at[:, 1].add(momentum).at[:, 2].add(kinetic)
        ni = len(net.weight)
        added = jnp.append(s.sum(axis=0), j[:, :ni].sum(axis=0) @ net.binding)
        exported = J[:, :ni]
        if reservoir is None and g.midplane is None:
            escaped = jnp.append(F[-1]-F[0], (exported[-1]-exported[0]) @ net.binding)
        else:
            escaped = jnp.stack((-jnp.append(F[0], exported[0] @ net.binding),
                                 jnp.append(F[-1], exported[-1] @ net.binding)))
        rates = None if tally is None else tally(j, J)
        return (h, valid, u + dt*(F[:-1]-F[1:]+s),
                populations + dt*(J[:-1]-J[1:]+j), added, escaped, boost, F[:, 0], rates, eddies)

    g, first, a, x, src, out, boost, f, rates, s1 = stage(grid, U, ions)
    h, second, b, y, src2, out2, boost2, f2, rates2, s2 = stage(g, a, x, grid, s1)
    result = (h, first & second, .5*(U+b), .5*(ions+y),
              .5*dt*(src+src2), .5*dt*(out+out2), .5*dt*(boost+boost2))
    if stages:
        extra = () if wake is None else (s2[0], s2[1], .5*(s1[2]+s2[2]), *s2[4:])
        result += ((g, a, f, f2, *extra),)
    if tally is not None:
        result += (jax.tree.map(lambda x, y: .5*dt*(x+y), rates, rates2),)
    return result
