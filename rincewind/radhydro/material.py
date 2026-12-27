"""Follow the wind boundary and optionally individual cells outside it."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import radial
from ..physics import GAMMA
from . import gas, occupied, riemann


class Mesh(NamedTuple):
    source: float
    bounds: tuple
    hot: np.ndarray
    widths: np.ndarray
    focus: tuple | None
    potential: tuple | None
    annuli: np.ndarray
    layer: np.ndarray | None = None


def setup(g, k, source, annuli, focus, potential, cells=0):
    x = g.edge
    if (isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or not 0 < k < len(x)-1 or x[k] < source):
        raise ValueError("material_face must index an interior face at or beyond the source")
    if (isinstance(cells, (bool, np.bool_)) or not isinstance(cells, (int, np.integer))
            or not 0 <= cells < len(x)-1-k):
        raise ValueError("material_cells must leave at least one cell between the layer and the wall")
    layer = x[k+1:k+cells+1] if cells else None
    if focus is not None:
        start, stop, factor = focus
        if not (x[k] <= start < stop < x[-1] and 1. <= factor < np.inf):
            raise ValueError("focus needs increasing radii ahead of the face and factor >= 1")
        focus = float(start), float(stop), float(factor)
    # Preserve the input spacing. Allow the inner grid to stretch more
    # far from the source than near its center.
    hot = np.log1p((x[:k]-x[0])/source) / np.log1p((x[k]-x[0])/source)
    widths = np.diff(x[k+cells:])/(x[-1]-x[k+cells])
    table = None
    if potential is not None:
        r = source*np.expm1(np.linspace(0., np.log1p((x[-1]-x[0])/source), 2049))
        r = np.unique(np.r_[x[0]+r[1:-1], g.center, x])
        phi = np.asarray(potential(r), float)
        if phi.shape != r.shape or not np.isfinite(phi).all():
            raise ValueError("Need a finite gravitational potential throughout the domain")
        table = r, phi
    return Mesh(float(source), (x[0], x[-1]), hot, widths, focus, table, np.asarray(annuli, float), layer)


def edges(mesh, radius, layer=None):
    a, b = mesh.bounds
    inner = a+mesh.source*jnp.expm1(mesh.hot*jnp.log1p((radius-a)/mesh.source))
    width = mesh.widths
    if mesh.focus is not None:
        start, stop, factor = mesh.focus
        x = jnp.clip((radius-start)/(stop-start), 0., 1.)
        smooth = x**3*(10.-15.*x+6.*x*x)
        weight = jnp.linspace(-1., 0., len(width))
        width = width*factor**(weight*smooth)
    rel = jnp.cumsum(width)
    anchors = jnp.atleast_1d(radius)
    if mesh.layer is not None:
        anchors = jnp.concatenate((anchors, mesh.layer if layer is None else layer))
    start = radius if mesh.layer is None else anchors[-1]
    outer = start+(b-start)*(rel[:-1]/rel[-1])
    return jnp.concatenate((inner, anchors, outer, jnp.array([b])))


@partial(jax.jit, static_argnames=("geometry",))
def grid(mesh, radius, layer=None, *, geometry=None):
    x = edges(mesh, radius, layer)
    if geometry is None:
        r = radial.centers(x)
        a, v, moment = 4*jnp.pi*x*x, radial.volumes(x), None
    else:
        a, v, r, moment = gas.tube_cells(x, geometry, jnp)
    def phi(y):
        return jnp.zeros_like(y) if mesh.potential is None else jnp.interp(y, *mesh.potential)
    source = jnp.diff(jnp.minimum(x/mesh.source, 1.)**3)
    return gas.Grid(x, r, a, v, phi(r), phi(x), source/source.sum(), moment)


def contact(lo, hi, k):
    """Pressure and speed of the middle HLLC wave at face k."""
    dl, vl, pl = hi[k-1, :3].T
    dr, vr, pr = lo[k, :3].T
    gl, gr = (hi[k-1, 5], lo[k, 5]) if lo.shape[1] > 4 else (GAMMA, GAMMA)
    cl, cr = jnp.sqrt(gl*pl/dl), jnp.sqrt(gr*pr/dr)
    al = dl*(jnp.minimum(vl-cl, vr-cr)-vl)
    ar = dr*(jnp.maximum(vl+cl, vr+cr)-vr)
    v = (pr-pl+al*vl-ar*vr)/(al-ar)
    p = pl+al*(v-vl)
    # Strong expansion can make the linear HLLC pressure negative.
    # Intersect the two rarefaction curves. Vacuum gives zero pressure
    # and is rejected by stage().
    exponent = (GAMMA-1.)/(2.*GAMMA)
    jump = cl+cr-.5*(GAMMA-1.)*(vr-vl)
    a = jnp.maximum(0., jump)/(cl+cr*(pl/pr)**exponent)
    rare_p = pl*a**(1./exponent)
    rare_v = vl+2.*cl*(1.-a)/(GAMMA-1.)
    return jnp.where(p > 0., p, rare_p), jnp.where(p > 0., v, rare_v)


def fitted(mesh, lo, hi):
    """Pressure and speed at each face with zero mass flux."""
    k = len(mesh.hot)
    if mesh.layer is None:
        p, v = contact(lo, hi, k)
        return k, p, v
    end = k+len(mesh.layer)+1
    p, v = riemann.star(hi[k-1:end-1, :3], lo[k:end, :3])
    if lo.shape[1] > 4:
        # The ideal-gas wave curves apply only to quiet faces.
        cp, cv = contact(lo, hi, jnp.arange(k, end))
        active = (hi[k-1:end-1, 5] > GAMMA) | (lo[k:end, 5] > GAMMA)
        p, v = jnp.where(active, cp, p), jnp.where(active, cv, v)
    return slice(k, end), p, v


def speeds(mesh, g, U, H=None, tensor=None):
    lo, hi, *_ = gas.reconstruct(g, U, H=H, tensor=tensor)
    marked, _, v = fitted(mesh, lo, hi)
    def positions(r):
        return edges(mesh, r) if mesh.layer is None else edges(mesh, r[0], r[1:])
    return jax.jvp(positions, (g.edge[marked],), (v,))[1]


def _swept(x, y, geometry):
    """Signed swept volume, in units of 4π/3 for spherical shells."""
    if geometry is None:
        return (y-x)*(y*y+y*x+x*x)
    volume = geometry.moments(jnp.minimum(x, y), jnp.maximum(x, y), jnp)[0]
    return jnp.where(y >= x, volume, -volume)


def _tube_radius(geometry, bounds, r, delta):
    """Invert the local volume increment without subtracting enclosed volumes."""
    def update(state):
        i, lo, hi, x, _ = state
        dx = (delta-_swept(r, x, geometry))/geometry.area(x, jnp)
        lo, hi = jnp.where(dx > 0., x, lo), jnp.where(dx < 0., x, hi)
        trial = x+dx
        done = abs(dx) <= 2*jnp.finfo(x.dtype).eps*x
        # Safeguard Newton steps across a throat. Retry with a smaller dt
        # if a face leaves the domain or the iteration does not converge.
        x = jnp.where(done | ((lo < trial) & (trial < hi)), trial, .5*(lo+hi))
        return i+1, lo, hi, x, jnp.all(done)

    lo, hi = (jnp.full_like(r, b) for b in bounds)
    initial = (0, lo, hi, r, False)
    return jax.lax.while_loop(lambda s: (s[0] < 20) & ~s[4], update, initial)[-2:]


def stage(mesh, g, U, dt, original=None, *, initial_mass=None, injection=0.,
          reservoir=None, geometry=None, H=None, tensor=None):
    lo, hi, force, q, dphi, balanced = gas.reconstruct(g, U, reservoir, H, tensor)
    marked, p, v = fitted(mesh, lo, hi)
    r = g.edge[marked]
    # Advance enclosed volume in both Runge–Kutta stages. In a sphere
    # factor out 4π/3 and invert the difference of cubes analytically.
    delta = 3.*dt*r*r*v if geometry is None else dt*g.area[marked]*v
    if original is not None:
        delta = .5*(delta+_swept(r, original.edge[marked], geometry))
    if geometry is None:
        trial = jnp.cbrt(r**3+delta)
        radius = r+delta/(r*r+r*trial+trial*trial)
        solved = True
        scale = 3.*dt*jnp.where(g.edge > 0., g.edge**2, 1.)
    else:
        radius, solved = _tube_radius(geometry, mesh.bounds, r, delta)
        scale = dt*jnp.where(g.area > 0., g.area, 1.)
    anchors = (radius,) if mesh.layer is None else (radius[0], radius[1:])
    h = grid(mesh, *anchors, geometry=geometry)
    volume = _swept(g.edge, h.edge, geometry)
    if original is not None:
        volume += _swept(original.edge, h.edge, geometry)
    motion = volume/scale
    flux = radial.face_fluxes(lo, hi, g.area, motion, g.face_phi, reservoir)
    index = GAMMA if tensor is None else tensor[2]
    # Only pressure and work cross material faces. Ions follow the mass flux.
    zero = jnp.zeros_like(p)
    fit = jnp.stack((zero, p, p*v, zero), axis=-1)
    flux = flux.at[marked].set(g.area[marked, None]*fit)
    if mesh.potential is not None:
        # Flow carries potential energy through moving faces. Also subtract
        # the potential change of the gas still in each moving shell.
        remaining = U[:, 0] + dt*(flux[:-1, 0]-flux[1:, 0]+injection*g.source)
        shift = remaining*(h.phi-g.phi)
        if original is not None:
            shift += initial_mass*(h.phi-original.phi)
        work = flux[:-1, 0]*dphi[0] - flux[1:, 0]*dphi[1] - shift/dt
        gravity = -U[:, 0]*jnp.diff(g.face_phi)/jnp.diff(g.edge)
        speed = q[:, 1]
        fast = q[:, 0]*speed**2 > index*q[:, 2]
        fast &= work*speed*gravity > 0.
        gravity = jnp.where(fast, work/jnp.where(fast, speed, 1.), gravity)
        force += jnp.where(balanced, 0., gravity)
    # During a rapid change of focus the actual swept volumes may differ
    # substantially from the speeds used to propose this step.
    rho, speed, pressure, _ = q.T
    rel = jnp.maximum(abs(speed-motion[:-1]), abs(speed-motion[1:]))
    travel = dt*(rel+jnp.sqrt(index*pressure/rho))
    good = solved & jnp.all(p > 0.) & jnp.all(jnp.diff(h.edge) > 0.)
    good &= jnp.all(travel <= .8*jnp.diff(g.edge))
    return h, occupied.flux(g, H, lo, hi, flux), force, good
