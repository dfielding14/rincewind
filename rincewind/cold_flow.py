"""Pressureless clouds on the same moving cells as the hot gas."""

from collections import namedtuple

import jax
import jax.numpy as jnp

from .physics import GAMMA, potential
from .radial import centers, volumes


TransportResult = namedtuple("TransportResult", "C outward force merged gravity_error ok")
_Cells = namedtuple("_Cells", "edge volume phi face_phi acceleration")


def velocity(C):
    """Mean radial speed, including empty shells."""
    mass, p = C[..., 0], C[..., 1]
    return jnp.where(mass > 0., p, 0.) / jnp.where(mass > 0., mass, 1.)


def _acceleration(r, gravity):
    vc, rt = gravity
    return -vc**2 * jnp.minimum(1., rt/r) / r


def _metrics(x, geometry):
    if geometry is None:
        return volumes(x), centers(x)
    volume, first, _ = geometry.moments(x[:-1], x[1:], jnp)
    return volume, first/volume


def _limit(C, w, distance, g, vsrc=None):
    v = velocity(C)
    speed = jnp.maximum(abs(v-w[:-1]), abs(v-w[1:]))
    active = C[..., 0] > 0.
    if vsrc is not None:
        injected = jnp.maximum(abs(vsrc-w[0]), abs(vsrc-w[1]))
        speed = speed.at[..., 0].max(jnp.where(vsrc > 0., injected, 0.))
        active = active.at[..., 0].set(active[..., 0] | (vsrc > 0.))
    signal = speed + jnp.sqrt(speed**2 + 2*abs(g)*distance)
    return jnp.min(jnp.where(active & (signal > 0.), 2*distance/signal, jnp.inf))


def wave_limit(C, x, w, gravity, cfl, vsrc, *, geometry=None):
    """Limit travel relative to both faces, including a half-step gravity kick."""
    volume, r = _metrics(x, geometry)
    area = 4*jnp.pi*x**2 if geometry is None else geometry.area(x, jnp)
    distance = cfl*volume/jnp.maximum(area[:-1], area[1:])
    return _limit(C, w, distance, _acceleration(r, gravity), vsrc)


def _cells(grid):
    a = -jnp.diff(grid.face_phi)/jnp.diff(grid.edge)
    return _Cells(grid.edge, grid.volume, grid.phi, grid.face_phi, a)


def wave_limit_grid(C, grid, motion, cfl, *, linear=False):
    """Time limit in s for populated cells. motion contains face speeds in cm/s.

    Apply to both the cloud inventory and any launch rates, then take the minimum.
    """
    distance = (jnp.minimum(cfl, .5)*jnp.diff(grid.edge) if linear
                else cfl*grid.volume/jnp.maximum(grid.area[:-1], grid.area[1:]))
    return _limit(C, motion, distance, _cells(grid).acceleration)


def launch_velocity(model):
    """Scalar launch speed or one speed per class, broadcast across cells."""
    speeds = getattr(model.mass, "velocities", None)
    return model.velocity if speeds is None else jnp.asarray(speeds)[:, None]


def launch_limits(model, x, motion, radius, cfl):
    """Per-cell crossing times for injection in the dimensionless wind solver."""
    if not model.mdot:
        return jnp.full_like(x[:-1], jnp.inf)
    # Preserve the original common launch interval for single-speed models.
    classes = (model,) if getattr(model.mass, "velocities", None) is None else model.classes()
    a, b, v = jnp.asarray([(c.launch_inner, c.launch_outer, c.velocity)
                            for c in classes if c.mdot]).T[..., None]
    launch = (x[1:] > a*radius) & (x[:-1] < b*radius)
    speed = jnp.maximum(abs(motion[1:]-v), abs(motion[:-1]-v))
    return jnp.where(launch, cfl*jnp.diff(x)/speed, jnp.inf).min(0)


def injection(model, grid, radius, *, geometry=None):
    """Launch rates [class, cell, 5], normalized over each modeled annulus.

    Use Clouds in cgs, with temperature = P/rho [erg/g]. Each active class
    must overlap the grid. Supply the grid's tube geometry for partial cells.
    """
    classes = model.classes()
    if not model.mdot:
        return jnp.zeros((len(classes), len(grid.phi), 5))

    def share(inner, outer):
        x = jnp.clip(grid.edge, radius*inner, radius*outer)
        vol = volumes(x) if geometry is None else geometry.moments(x[:-1], x[1:], jnp)[0]
        return vol/vol.sum()

    annuli = getattr(model.mass, "annuli", None)
    fraction = (share(model.launch_inner, model.launch_outer) if annuli is None
                else jax.vmap(share)(*jnp.asarray(annuli).T))
    rate = jnp.asarray([c.mdot for c in classes])[:, None]
    mass = jnp.where(rate > 0., rate*fraction, 0.)
    count = mass/jnp.asarray([c.mass for c in classes])[:, None]
    hc = GAMMA/(GAMMA-1)*model.temperature
    v = launch_velocity(model)
    energy = mass*(.5*v**2 + hc + grid.phi)
    return jnp.stack((mass, mass*v, energy, jnp.zeros_like(mass), count), -1)


def _mean_area(grid, next_grid):
    # Starting from a fixed inner face, cumulative changes in cell volume
    # give the signed volume swept by every face. Use endpoint areas when
    # their trapezoidal integral agrees to the precision of this subtraction.
    dx = next_grid.edge-grid.edge
    area = .5*(grid.area+next_grid.area)
    sweep = jnp.r_[0., jnp.cumsum(next_grid.volume-grid.volume)]
    scale = jnp.r_[0., jnp.cumsum(grid.volume+next_grid.volume)]
    small = abs(area*dx-sweep) <= 8*jnp.finfo(sweep.dtype).eps*scale
    return jnp.where((dx == 0.) | small, area, sweep/jnp.where(dx == 0., 1., dx))


def transport_grid(C, grid, next_grid, dt, src, hc, sink=False, *, area=None, source_phi=None,
                   faces=False, linear=False):
    """Transport class inventories on a cgs grid with a prescribed potential.

    C and src hold M, p, E, wind mass, count and optional passive inventories
    or their launch rates. Set hc=None to transport enthalpy stored in E.
    Pass the launch potential if it differs from the endpoint average.
    With linear=True, reconstruct mass per radial length. Otherwise area is
    the mean area along each face displacement. A moving inner face requires
    an open sink and, for volume transport, an explicit area.
    With faces=True, outward contains separate inner and outer transfers.
    """
    fixed = next_grid.edge[0] == grid.edge[0]
    valid = fixed | (sink & (linear or area is not None))
    if linear:
        area = None
    else:
        if area is None:
            area = grid.area if next_grid is grid else _mean_area(grid, next_grid)
        valid &= jnp.all(area >= 0.)
    if source_phi is None:
        source_phi = .5*(grid.phi+next_grid.phi)
    result = _transport(jnp.asarray(C), _cells(grid), _cells(next_grid), dt,
                        jnp.asarray(src), hc, sink, area, source_phi, faces)
    return result._replace(ok=result.ok & valid)


def transport_step(C, x, xn, dt, src, gravity, hc, sink, *, geometry=None):
    """Transport with the analytic halo acceleration and midpoint launch potential."""
    def cells(edges):
        vol, r = _metrics(edges, geometry)
        return _Cells(edges, vol, potential(r, *gravity), potential(edges, *gravity),
                      _acceleration(r, gravity))

    _, mid = _metrics(.5*(x+xn), geometry)
    area = (4*jnp.pi/3)*(x*x + x*xn + xn*xn) if geometry is None else geometry.mean_area(x, xn, jnp)
    return _transport(C, cells(x), cells(xn), dt, src, hc, sink, area, potential(mid, *gravity))


def _line_fractions(mass, width, left, right):
    """Outgoing fractions from a limited linear profile of mass per length."""
    q = mass/width
    a, b = jnp.diff(q)[:-1], jnp.diff(q)[1:]
    h = width[1:-1]
    # Extrapolate the centered radial slope by half the cell width.
    # Bound both face values by their respective neighbors.
    centered = (a+b)*(h/(width[:-2]+2*h+width[2:]))
    bound = jnp.minimum(abs(a), abs(b))
    change = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(bound, abs(centered))
    delta = jnp.zeros_like(q).at[1:-1].set(change)/jnp.where(q > 0., q, 1.)
    lo, hi = left/width, right/width
    ok = jnp.all(((lo+hi) <= 1.) | (mass == 0.))

    def take(distance, excess):
        # Each face density can represent half the donor's width. A
        # larger sweep on a shrinking mesh also draws from the far half.
        near = jnp.minimum(distance, .5)
        return near*(1.+excess) + (distance-near)*(1.-excess)

    # Protect against roundoff and keep rejected trials nonnegative.
    lo = jnp.minimum(take(lo, -delta), 1.)
    hi = jnp.minimum(take(hi, delta), 1.-lo)
    return lo, hi, ok


def _transport(C, grid, next_grid, dt, src, hc, sink, area, phis, faces=False):
    """Advance M, Mv, M(v²/2 + hc + Phi), wind mass and cloud count.

    The source has the same energy closure at the midpoint mesh. Two gravity
    half-kicks bracket upwind transport with SSPRK2. A fixed
    inner wall reflects incident streams unless the sink is open. Neither
    open boundary supplies clouds. Outward flux and force are time integrals.

    Energy is reconstructed from bulk motion and enthalpy. Merged is the kinetic
    energy lost to averaging, and gravity_error is the excess of available
    gravitational work over the kinetic energy imparted by the kicks.
    """
    if C.ndim == 3:
        # Classes can pass through each other. Average streams only within each class.
        r = jax.vmap(lambda c, s: _transport(c, grid, next_grid, dt, s, hc, sink, area, phis, faces))(C, src)
        return TransportResult(r.C, r.outward.sum(0), r.force.sum(), r.merged.sum(0),
                               r.gravity_error.sum(0), r.ok.all())
    phi, phin = grid.phi, next_grid.phi
    dx = next_grid.edge-grid.edge
    vs = velocity(src)
    thermal = hc is None
    if thermal:
        # Store extensive enthalpy in the working energy column. It travels
        # with each donor independently of changes in the bulk velocity.
        C = C.at[:, 2].add(-C[:, 0]*(.5*velocity(C)**2 + phi))
        src = src.at[:, 2].add(-src[:, 0]*(.5*vs**2 + phis))
        hc = 0.
    source = dt*src

    def kick(state, cells):
        dv = .5*dt*cells.acceleration
        impulse = state[:, 0]*dv
        work = impulse*(velocity(state) + .5*dv)
        return state.at[:, 1].add(impulse), impulse.sum(), work

    def stage(state, cells):
        v = velocity(state)
        back = jnp.maximum(dx[:-1]-dt*v, 0.)
        ahead = jnp.maximum(dt*v-dx[1:], 0.)
        if area is None:
            lo, hi, ok = _line_fractions(state[:, 0], jnp.diff(cells.edge), back, ahead)
        else:
            lo = area[:-1]*back/cells.volume
            hi = area[1:]*ahead/cells.volume
            ok = jnp.all(((lo+hi) <= 1.) | (state[:, 0] == 0.))
        stay = 1.-(lo+hi)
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

        face = cells.face_phi
        # Incoming potential energy in excess of that assigned at the
        # final centroid. This form avoids subtracting two large energies.
        binding = ((recv_lo[:, 0]-left[:, 0])*(face[:-1]-phin)
                   + (recv_hi[:, 0]-right[:, 0])*(face[1:]-phin))
        inner, outer = left[0]-wall, right[-1]
        e0 = inner[0]*(.5*v[0]**2 + hc + face[0])
        e1 = outer[0]*(.5*v[-1]**2 + hc + face[-1])
        outward = jnp.stack((inner, outer)) if faces else inner+outer
        energy = jnp.stack((e0, e1)) if faces else e0+e1
        if thermal:
            energy += outward[..., 2]
        outward = outward.at[..., 2].set(energy)
        return new, outward, -2*wall[1], loss, binding, ok

    start, impulse1, work1 = kick(C, grid)
    pred, out1, wall1, loss1, bind1, ok1 = stage(start, grid)
    end, out2, wall2, loss2, bind2, ok2 = stage(pred, next_grid)
    avg = .5*(start+end)
    mean = velocity(avg)
    # The RK convex combination itself averages two different velocities.
    merged = (.5*(loss1+loss2) + .25*(start[:, 0]*(velocity(start)-mean)**2
                                     + end[:, 0]*(velocity(end)-mean)**2))
    final, impulse2, work2 = kick(avg, next_grid)
    energy = final[:, 0]*(.5*velocity(final)**2 + hc + phin)
    final = final.at[:, 2].set(energy + final[:, 2] if thermal else energy)
    error = (C[:, 0]*(phi-phin) + source[:, 0]*(phis-phin)
             + .5*(bind1+bind2) - work1 - work2)
    impulse = impulse1 + impulse2 + .5*(wall1+wall2)
    ok = ok1 & ok2 & jnp.all(jnp.diff(next_grid.edge) > 0.) & jnp.all(jnp.isfinite(final))
    return TransportResult(final, .5*(out1+out2), impulse, merged, error, ok)
