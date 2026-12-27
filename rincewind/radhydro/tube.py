"""Stationary absorption and isotropic emission in an open circular lobe.

At each inclination, keep rays that see the source disk separate from
the rest. The adjacent faces share through rays. All other rays have
one or both ends on the open sides. See docs/radhydro-tube.md.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import rays


class Paths(NamedTuple):
    mu: np.ndarray        # positive axial direction cosines
    weight: np.ndarray    # solid angle divided by 4 pi, sums to 1/2
    cap: np.ndarray       # projected areas [face, angle, first marked face]
    through: np.ndarray   # projected areas of rays crossing both faces
    wall: np.ndarray      # projected area for rays crossing only the side
    length: np.ndarray    # path lengths [cell, angle, through / other]
    volume: np.ndarray    # gas volumes [cm^3]
    source: rays.SourceGrid | None = None
    faces: np.ndarray | None = None


def overlap(a, b, d, xp):
    """Area shared by disks of radii a, b with centers d apart."""
    x = .5*(d + (a-b)*(a+b)/xp.where(d > 0., d, 1.))

    def segment(r, offset):
        angle = xp.arccos(xp.clip(offset/xp.where(r > 0., r, 1.), -1., 1.))
        return r*r*(angle - xp.sin(angle)*xp.cos(angle))

    full = xp.pi*xp.minimum(a, b)**2
    lens = xp.clip(segment(a, x) + segment(b, d-x), 0., full)
    return xp.where(d <= abs(a-b), full, xp.where(d >= a+b, 0., lens))


@jax.jit
def _visible(z, r, mu, slope, cap, common, faces):
    """Sort rays by the first marked face they cross going up the lobe.

    In a convex tube the area seeing any earlier face is a disk overlap.
    Otherwise restrict each estimate to the rays still present, allowing
    only as many to leave the tube as can exit through the side.
    """
    k = jnp.searchsorted(z[:, 0], faces)
    marks = faces[:, None]
    first = jnp.zeros((len(faces)+1, len(mu))).at[0].set(cap[0])

    def advance(start, row):
        height, radius, end, both = row
        visible = mu*overlap(r[k], radius, abs(height-marks)*slope, jnp)
        targets = jnp.vstack((visible, both))

        def assign(state, family):
            used, available = state
            target, width = family
            remaining = jnp.maximum(both-used, 0.)
            available -= width
            lo = jnp.maximum(remaining-available, 0.)
            hi = jnp.minimum(width, remaining)
            share = jnp.minimum(hi, jnp.maximum(lo, target-used))
            return (used+share, available), share

        initial = jnp.zeros_like(both), start.sum(0)
        (used, _), through = jax.lax.scan(assign, initial, (targets, start))
        # Rays entering through the side can see only later marked faces.
        next_face = jnp.sum(marks < height)
        cap = through.at[next_face].add(jnp.maximum(end-used, 0.))
        return cap, (cap, through)

    _, (ends, through) = jax.lax.scan(advance, first, (z[1:], r[1:], cap[1:], common))
    return jnp.concatenate((first[None], ends)).swapaxes(1, 2), through.swapaxes(1, 2)


def geometry(edges, area, volume, n=16, *, radius=None, faces=None, xp=np):
    """Connect circular faces by frusta and conserve each cell volume.

    The stellar radius and any additional marked faces must be in edges.
    Disk overlaps give the projected areas visible through these faces.
    """
    # Integrate dmu/2 with mu=1-x^2 to resolve narrow axial beams.
    nodes, weights = np.polynomial.legendre.leggauss(n)
    x = (nodes+1)/2
    mu, weight = xp.asarray(1-x*x), xp.asarray(.5*x*weights)
    slope = xp.sqrt(1-mu*mu)/mu
    z = xp.asarray(edges)[:, None]
    area = xp.asarray(area)[:, None]
    volume = xp.asarray(volume)
    r = xp.sqrt(area/xp.pi)
    a, b = r[:-1], r[1:]
    d = xp.diff(z, axis=0)*slope
    cap = mu*area
    common = xp.minimum(mu*overlap(a, b, d, xp), xp.minimum(cap[:-1], cap[1:]))

    # Projection of the hull of two offset disks beyond the larger disk.
    angle = xp.arccos(xp.minimum(1., abs(a-b)/xp.where(d > 0., d, 1.)))
    extra = mu*(a+b)*(d*xp.sin(angle)-abs(a-b)*angle)
    wall = xp.maximum(0., extra-(xp.minimum(cap[:-1], cap[1:])-common))

    if radius is None and faces is None:
        cap, through = cap[..., None], common[..., None]
    else:
        marks = xp.asarray([] if faces is None else faces)
        if radius is not None:
            marks = xp.append(marks, radius)
        marked = _visible(z, r, mu, slope, cap, common, xp.sort(marks))
        cap, through = map(xp.asarray, marked)

    # Through lengths are h/mu on a frustum. Give all other rays
    # their common mean length, rescaling both for a curved area law.
    full = mu*(area[:-1]+xp.pi*a*b+area[1:])/3
    long = volume[:, None]/xp.where(full > 0., full, 1.)
    rest = ((cap[:-1]-through)+(cap[1:]-through)).sum(-1)+wall
    short = long*xp.clip((full-through.sum(-1))/xp.where(rest > 0., rest, 1.), 0., 1.)
    return Paths(mu, weight, cap, through, wall, xp.stack((long, short), axis=-1),
                 volume, faces=faces)


@partial(jax.jit, static_argnames=("model", "n"))
def paths(grid, model, n, faces=None):
    """Split a straddling cell at the stellar surface, also on moving grids."""
    source = rays.split(grid, model.R, geometry=model, faces=faces)
    volume = grid.volume[source.parent]*source.fraction
    p = geometry(source.edge, model.area(source.edge, jnp), volume, n,
                 radius=model.R, faces=faces, xp=jnp)
    return p._replace(source=source)


@jax.jit
def transport(paths, opacity, emitted, background):
    """Return scalar and axial photon paths, boundary rates and incident light.

    opacity [cm^-1] and emitted [photons/s] include all carriers per
    cell and group. The same isotropic background [cm^-2 s^-1 sr^-1]
    enters both ends and the walls. Escaping photons never re-enter.
    """
    mu, weight = paths.mu, paths.weight
    sky = 4*jnp.pi*weight[:, None]*background
    cap = paths.cap
    layers = paths.through, paths.wall, paths.length, paths.volume, opacity, emitted

    def cross(beam, layer):
        start, end, through, wall, length, volume, k, photons = layer
        leave, enter = start-through, end-through
        a, b = leave.sum(-1), enter.sum(-1)
        # Angular photon rates per projected area, for through and side paths.
        ds = length[..., None]
        born = ds*(weight[:, None, None]*photons/jnp.where(volume > 0., volume, 1.))
        p, e, local = rays.weights(ds*k)
        glow = e*born
        along = p[:, :1]*beam + glow[:, :1]
        oblique = p[:, 1]*sky + glow[:, 1]
        outgoing = through[..., None]*along + enter[..., None]*oblique[:, None]
        intensity = outgoing/jnp.where(end > 0., end, 1.)[..., None]

        spill = (leave[..., None]*beam).sum(1)
        escape = p[:, 1]*spill + glow[:, 1]*a[:, None] + oblique*wall[:, None]
        inlet = jnp.stack(((through[..., None]*beam).sum(1),
                           spill + (b+wall)[:, None]*sky), axis=1)
        surface = jnp.stack((through.sum(-1), a+b+wall), axis=1)
        mean = e*inlet + local*born*surface[..., None]
        path = (ds*mean).sum(1)
        return intensity, (path.sum(0), mu @ path, escape.sum(0), mu @ escape)

    def sweep(reverse):
        start, end = (cap[1:], cap[:-1]) if reverse else (cap[:-1], cap[1:])
        initial = jnp.broadcast_to(sky[:, None], (len(mu), cap.shape[-1], sky.shape[-1]))
        beam, (path, flux, side, impulse) = jax.lax.scan(
            cross, initial, (start, end, *layers), reverse=reverse)
        face = (beam*cap[0 if reverse else -1, ..., None]).sum(1)
        return path, flux, face.sum(0), side.sum(0), mu @ face + impulse.sum(0)

    down, back, lower, left, minus = sweep(True)
    up, forward, upper, right, plus = sweep(False)
    flux = forward-back
    sides = left+right
    boundary = jnp.stack((lower, upper, sides, plus-minus, (opacity*flux).sum(0)))
    light = rays.Light(up+down, flux, lower+upper+sides, None, boundary)
    surface = ((cap[:-1]-paths.through)+(cap[1:]-paths.through)).sum(-1)+2*paths.wall
    incoming = ((cap[0]+cap[-1]).sum(-1) + surface.sum(0)) @ sky
    return light, incoming


def stellar_transport(paths, opacity, stars, wind, background):
    g = paths.source
    emitted = g.stars[:, None]*stars + g.fraction[:, None]*wind[g.parent]
    light, incoming = transport(paths, opacity[g.parent], emitted, background)
    def join(x):
        return jnp.zeros_like(opacity).at[g.parent].add(x)
    return light._replace(path=join(light.path), radial=join(light.radial)), incoming
