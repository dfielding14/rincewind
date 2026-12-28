"""Radial ALE finite volumes. Each shell stores M, Mv, E + M Phi and wind mass."""

import jax.numpy as jnp
import numpy as np

from .physics import GAMMA, potential
from .riemann import hllc, primitive


def volumes(x, geometry=None):
    a, b = x[:-1], x[1:]
    if geometry is not None:
        return geometry.moments(a, b, np if isinstance(x, np.ndarray) else jnp)[0]
    return (4 * jnp.pi / 3) * (b - a) * (a*a + a*b + b*b)


def centers(x, geometry=None):
    a, b = x[:-1], x[1:]
    if geometry is not None:
        volume, first, _ = geometry.moments(a, b, np if isinstance(x, np.ndarray) else jnp)
        return first/volume
    return .75 * (a+b) * (a*a + b*b) / (a*a + a*b + b*b)


def primitives(U, x, gravity, geometry=None):
    u = U / volumes(x, geometry)[:, None]
    phi = potential(centers(x, geometry), *gravity)
    gas = u[:, :3].at[:, 2].add(-u[:, 0] * phi)
    return jnp.column_stack((primitive(gas, GAMMA), u[:, 3] / u[:, 0]))


def reconstruct(q, x, r, offset):
    """Limit primitive perturbations about the local background."""
    dl, dr, prev, nxt = offset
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


def inflow_offsets(q, balance):
    """Local changes in the steady solution at faces and neighboring centers."""
    center, face = balance
    dq = jnp.diff(center, axis=0)
    offset = jnp.stack((face[:-1]-center, face[1:]-center,
                        jnp.vstack((jnp.zeros(3), -dq)), jnp.vstack((dq, jnp.zeros(3)))))
    # Scale density and pressure changes with the local state, in particular
    # where a displaced cooling layer makes the pressure drop very steep.
    scale = (q[:, :3]/center).at[:, 1].set(1.)
    return jnp.pad(offset*scale, ((0, 0), (0, 0), (0, 1)))


def halo_offsets(q, phi, face_phi):
    # Subtract the local isothermal equilibrium when limiting in the halo.
    dphi = jnp.stack((face_phi[:-1]-phi, face_phi[1:]-phi,
                      jnp.r_[0., -jnp.diff(phi)], jnp.r_[jnp.diff(phi), 0.]))
    depth = -dphi * (q[:, 0] / q[:, 2])
    # Above Mach 1 a steady flow is closer to unstratified than to hydrostatic.
    subsonic = q[:, 0]*q[:, 1]**2 < GAMMA*q[:, 2]
    hydrostatic = subsonic & (jnp.max(abs(depth), axis=0) <= 1.)
    offset = jnp.expm1(jnp.where(hydrostatic, depth, 0.))
    offset = offset[:, :, None] * (q * jnp.array([1., 0., 1., 0.]))
    return offset, dphi, hydrostatic


def wall_pressure(q):
    """Inner reflecting pressure from the wave curve with the local gas index."""
    rho, u, p = q[:3]
    gamma = q[5] if q.shape[0] > 4 else GAMMA
    mach = u/jnp.sqrt(gamma*p/rho)
    rare = jnp.maximum(1.-.5*(gamma-1.)*mach, 0.)**(2*gamma/(gamma-1.))
    x = -.25*(gamma+1.)*mach
    shock = 1.-gamma*mach*(x+jnp.sqrt(1.+x*x))
    return p*jnp.where(mach > 0., rare, shock)


def pressure_outlet(q, back_pressure):
    """Flux, pressure and velocity at a stationary one-way inner outlet."""
    rho, u, p = q[:3]
    gamma = q[5] if q.shape[0] > 4 else GAMMA
    g = gamma-1.
    c = jnp.sqrt(gamma*p/rho)
    wall = wall_pressure(q)
    ratio = jnp.minimum(back_pressure, wall)/p
    # A rarefaction reaches the outlet at most up to the sonic point.
    sonic = jnp.clip((2.-g*u/c)/(gamma+1.), 0., 1.)
    t = jnp.maximum(sonic, ratio**(.5*g/gamma))
    d = t**(2./g)
    expansion = jnp.array([rho*d, u+2.*c*(t-1.)/g, p*d*t*t])
    # A compression changes the outlet only if its shock enters the gas.
    speed = jnp.sqrt(((gamma+1.)*ratio+g)*p/(2.*rho))
    z = jnp.where(u+speed > 0., ratio, 1.)
    a = g/(gamma+1.)
    shock = jnp.array([rho*(z+a)/(1.+a*z), u+(z-1.)*p/(rho*speed), p*z])
    density, velocity, pressure = jnp.where(ratio > 1., shock, expansion)
    closed = back_pressure >= wall
    velocity = jnp.where(closed, 0., jnp.minimum(velocity, 0.))
    pressure = jnp.where(closed, wall, pressure)
    # Match the active internal energy in hllc when the frozen pressure
    # index mixes isotropic and axial stresses. Carry the excess with mass.
    excess = .75*(gamma-GAMMA)*(3.-gamma)*p/(g*rho)
    mass = density*velocity
    energy = mass*(.5*velocity**2+excess)+velocity*gamma*pressure/g
    return jnp.array([mass, mass*velocity+pressure, energy]), pressure, velocity


def inflow_fluxes(flux, lo, hi, outer, *, back_pressure=None, probes=None, sample=None):
    if back_pressure is None:
        # Outward gas sees a reflecting inner face. The sign of a nominally
        # zero Riemann mass flux must not choose the pressure at that wall.
        mirror = lo[0, 1] > 0.
        sink_p = jnp.where(mirror, wall_pressure(lo[0]), lo[0, 2])
        sink_v = 0.
        wall = jnp.array([0., sink_p, 0.])
        replace = mirror | (flux[0, 0] > 0.)
        flux = flux.at[0].set(jnp.where(replace, wall, flux[0]))
    else:
        sink, sink_p, sink_v = pressure_outlet(lo[0], back_pressure)
        flux = flux.at[0].set(sink)
        replace = True
    # Prescribe inflow mass and entropy. The interior supplies the pressure.
    rho, speed, p = outer
    pressure = hi[-1, 2]
    density = rho * (pressure/p)**(1/GAMMA)
    mass = rho * speed
    v = mass/density
    energy = mass * (.5*v*v + GAMMA/(GAMMA-1)*pressure/density)
    incoming = jnp.array([mass, mass*v+pressure, energy])
    inflow = hi[-1, 1] < 0.
    flux = flux.at[-1].set(jnp.where(inflow, incoming, flux[-1]))
    if probes is None:
        return flux
    face_p, face_v, hlle = sample
    sink = (probes == 0) & replace
    supply = (probes == len(lo)) & inflow
    face_p = jnp.where(sink, sink_p, jnp.where(supply, pressure, face_p))
    face_v = jnp.where(sink, sink_v, jnp.where(supply, v, face_v))
    return flux, (face_p, face_v, hlle & ~(sink | supply))


def face_fluxes(lo, hi, area, w, face_phi, reservoir, *, probes=None):
    """Solve at each moving face and advect potential energy and wind mass."""
    tensor = lo.shape[1] > 4
    left = jnp.vstack((jnp.asarray(lo[0]).at[1].multiply(-1.), hi))
    right = jnp.vstack((lo, hi[-1]))
    back = getattr(reservoir, "back_pressure", None)
    if reservoir is not None and back is None:
        # Absorb supersonic accretion. At subsonic inflow the exterior supplies
        # the incoming acoustic characteristic through the boundary Riemann solve.
        index = lo[0, 5] if tensor else GAMMA
        sound = jnp.sqrt(index*lo[0, 2]/lo[0, 0])
        if tensor:
            quiet = (lo[0, 1] <= 0.) & (lo[0, 1] >= -sound)
            left = left.at[0, 4:].set(jnp.where(quiet, jnp.array([1., GAMMA]), left[0, 4:]))
        ghost = jnp.where(lo[0, 1] < -sound, lo[0, :3], reservoir.inner)
        left = left.at[0, :3].set(jnp.where(lo[0, 1] <= 0., ghost, left[0, :3]))
    eos = (left[:, 5], right[:, 5]) if tensor else None
    flux = hllc(left[:, :3], right[:, :3], w, GAMMA, probes=probes, eos=eos)
    if probes is not None:
        flux, sample = flux
    if reservoir is not None:
        if probes is None:
            flux = inflow_fluxes(flux, lo, hi, reservoir.outer, back_pressure=back)
        else:
            flux, sample = inflow_fluxes(flux, lo, hi, reservoir.outer, back_pressure=back,
                                         probes=probes, sample=sample)
        right = right.at[-1, 3].set(0.)
    flux = flux.at[:, 2].add(flux[:, 0] * face_phi)
    fraction = jnp.where(flux[:, 0] >= 0., left[:, 3], right[:, 3])
    F = area[:, None] * jnp.column_stack((flux, flux[:, 0]*fraction))
    if probes is None:
        return F
    pressure, velocity, hlle = sample
    mass = F[probes, 0]
    return F, jnp.column_stack((pressure*w[probes]*area[probes], .5*mass*velocity**2,
                               mass*face_phi[probes], hlle))


def halo_gravity(q, x, area, w, *, r, vc, F, dphi, geometry=None):
    """Limit the gravitational force where the gas is supersonic or its scale height unresolved."""
    rho, v, p, _ = q.T
    if geometry is None:
        gravity_force = -.5*vc**2*rho*jnp.diff(area)
    else:
        # The potential gradient is vc²/r even if the tube is contracting.
        gravity_force = -vc**2*rho*geometry.moments(x[:-1], x[1:], jnp)[2]
    # The energy flux advects Phi at the faces. Subtract the change of
    # the cell's own potential, including motion of its volume centroid.
    volume_drdt = area[1:]*w[1:]*(x[1:]-r) + area[:-1]*w[:-1]*(r-x[:-1])
    work = F[:-1, 0]*dphi[0] - F[1:, 0]*dphi[1] - rho*vc**2*volume_drdt/r
    # In cold ballistic gas a small error in v*F_grav can exhaust all
    # the heat in one crossing. Limit only that excess kinetic work.
    heat = volumes(x, geometry)*p/(GAMMA-1)
    limit = work + heat*abs(v)/jnp.diff(x)
    fast = (rho*v*v > GAMMA*p) & (v*gravity_force > limit)
    return jnp.where(fast, jnp.minimum(0., limit/jnp.where(fast, v, 1.)), gravity_force)


def rate(q, x, area, w, gravity, reservoir, *, probes=None, geometry=None):
    """Fluxes and geometric sources on a moving radial mesh.

    Optional face indices add columns for pressure work, kinetic and potential
    energy flux, and an HLLE indicator. The first three are outward powers.
    Subtract them from the hydro energy flux to obtain transported enthalpy
    including numerical diffusion.
    """
    r = centers(x, geometry)
    vc, rt = gravity
    phi = potential(r, vc, rt)
    face_phi = potential(x, vc, rt)
    balance = None if reservoir is None else reservoir.balance
    if balance is not None:
        offset = inflow_offsets(q, balance)
    else:
        offset, dphi, hydrostatic = halo_offsets(q, phi, face_phi)
    lo, hi, dp = reconstruct(q, x, r, offset)
    F = face_fluxes(lo, hi, area, w, face_phi, reservoir, probes=probes)
    if probes is not None:
        F, extra = F

    # Pressure supplies the geometric force P dA/dr. For the limited
    # linear perturbation, integrate (x-r) dA/dr by parts.
    if geometry is None:
        moment = 2 * volumes(x) - r * jnp.diff(4 * jnp.pi * x**2)
    else:
        A = geometry.area(x, jnp)
        moment = (x[1:]-r)*A[1:] + (r-x[:-1])*A[:-1] - volumes(x, geometry)
    if balance is not None:
        center, face = balance
        rho, speed, pressure = face.T
        force = jnp.diff(area*(rho*speed**2+pressure))
        if geometry is None:
            force += jnp.diff(area)*((q[:, 2]-center[:, 2])-.5*vc**2*(q[:, 0]-center[:, 0]))
        else:
            inverse_r = geometry.moments(x[:-1], x[1:], jnp)[2]
            force += jnp.diff(area)*(q[:, 2]-center[:, 2]) - vc**2*inverse_r*(q[:, 0]-center[:, 0])
    else:
        force = area[1:] * (q[:, 2]+offset[1, :, 2]) - area[:-1] * (q[:, 2]+offset[0, :, 2])
        gravity_force = halo_gravity(q, x, area, w, r=r, vc=vc, F=F, dphi=dphi, geometry=geometry)
        force += jnp.where(hydrostatic, 0., gravity_force)
    force += moment * dp
    rhs = (F[:-1]-F[1:]).at[:, 1].add(force)
    return (rhs, F, force) if probes is None else (rhs, F, force, extra)
