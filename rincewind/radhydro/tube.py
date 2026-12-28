"""Absorption and isotropic emission in an open circular lobe.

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
from .disk import Disk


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
    twin: tuple | None = None   # cap, through for inward rays from a symmetric lobe
    pieces: np.ndarray | None = None   # cm [cell, piece, angle, through / other]
    target: float | None = None        # requested travel time per piece [s]


def emission_faces(edge, emitted, radius, count=2, *, quantiles=(.95,)):
    """Suggest extra tube_faces [cm] around one or two emitting regions.

    Give wind photon rates [1/s] per gas cell, optionally by group.
    Consider cells whose upper face lies strictly between the stellar
    surface and outer boundary. For count=2, split this distribution
    to minimize the rate-weighted height variance within the two regions.
    Mark the first face enclosing each requested fraction of the rate
    per region. Try (.5, .95) to resolve the interior of a broad source.
    """
    z, q = np.asarray(edge, float), np.asarray(emitted, float)
    if (z.ndim != 1 or len(z) < 2 or not np.all(np.isfinite(z))
            or np.any(np.diff(z) <= 0.) or not z[0] <= radius <= z[-1]):
        raise ValueError("Need increasing gas edges containing the stellar surface")
    if count not in (1, 2):
        raise ValueError("Choose one or two emitting regions")
    f = np.atleast_1d(np.asarray(quantiles, float))
    if f.ndim != 1 or not f.size or not np.all((f > 0.) & (f <= 1.)):
        raise ValueError("Give emission quantiles in (0, 1]")
    if (q.ndim not in (1, 2) or len(q) != len(z)-1
            or np.any(q < 0.) or not np.all(np.isfinite(q))):
        raise ValueError("Give nonnegative photon rates by cell or by cell and group")
    q = q.sum(axis=1) if q.ndim == 2 else q
    use = (z[1:-1] > radius) & (q[:-1] > 0.)
    z, q = z[1:-1][use], q[:-1][use]
    if len(z) <= count:
        return z

    cuts = []
    if count == 2:
        # Test each cut using the separation of the two weighted means.
        def sums(a):
            return a.cumsum()[:-1], a[::-1].cumsum()[-2::-1]
        left, right = sums(q)
        a, b = sums(q*(z-z[0]))
        gain = (left/q.sum())*(right/q.sum())*(b/right-a/left)**2
        cuts.append(gain.argmax()+1)

    marks = []
    for h, w in zip(np.split(z, cuts), np.split(q, cuts)):
        cumulative = w.cumsum()
        marks.extend(h[np.searchsorted(cumulative, f*cumulative[-1])])
    return np.unique(marks)


def overlap(a, b, d, xp):
    """Area shared by disks of radii a, b with centers d apart."""
    x = .5*(d + (a-b)*(a+b)/xp.where(d > 0., d, 1.))

    def segment(r, offset):
        angle = xp.arccos(xp.clip(offset/xp.where(r > 0., r, 1.), -1., 1.))
        return r*r*(angle - xp.sin(angle)*xp.cos(angle))

    full = xp.pi*xp.minimum(a, b)**2
    lens = xp.clip(segment(a, x) + segment(b, d-x), 0., full)
    return xp.where(d <= abs(a-b), full, xp.where(d >= a+b, 0., lens))


def _aperture(z, r, slope, first):
    """Area still visible from the marked disk through each higher face.

    In a common transverse plane, disk centers advance by slope * dz.
    The squared heights of their arcs differ by a linear function of
    transverse position. A new disk can remove only the leftmost arcs
    of the shared aperture. For each angle, keep the index of the next
    arc to the right and the coordinate where it begins.
    """
    angle = jnp.arange(len(slope))
    zero = jnp.zeros((len(z), len(slope)), dtype=z.dtype)
    stack = zero.astype(jnp.int32), zero, zero

    def push(stack, i):
        parent, right, area = stack

        def crossing(j):
            d = (z[i]-z[j])*slope
            t = .5*(d+(r[j]-r[i])*(r[j]+r[i])/jnp.where(d > 0., d, 1.))
            # Marked faces may coincide with gas edges.
            t = jnp.where(d > 0., t, jnp.where(r[j] > r[i], jnp.inf, -jnp.inf))
            pop = (j > first) & (t >= right[j, angle])
            return j, d, t, pop

        prev = jnp.full(len(slope), jnp.maximum(i-1, 0), dtype=jnp.int32)
        j, d, t, _ = jax.lax.while_loop(
            lambda a: jnp.any(a[3]),
            lambda a: crossing(jnp.where(a[3], parent[a[0], angle], a[0])),
            crossing(prev))
        # All cuts since disk j occurred inside the part now removed.
        lens = overlap(r[j], r[i], d, jnp)
        shared = area[j, angle]
        # Subtract from the larger area first to retain narrow apertures.
        keep = jnp.minimum(shared, lens) - (jnp.pi*r[j]**2 - jnp.maximum(shared, lens))
        keep = jnp.clip(keep, 0., jnp.minimum(lens, area[prev, angle]))
        keep = jnp.where(i <= first, jnp.pi*r[i]**2, keep)
        stack = parent.at[i].set(j), right.at[i].set(t-d), area.at[i].set(keep)
        return stack, None

    return jax.lax.scan(push, stack, jnp.arange(len(z)))[0][2]


@jax.jit
def _visible(z, r, mu, slope, cap, common, faces):
    """Group rays by the first marked face they cross going up the lobe."""
    k = jnp.searchsorted(z[:, 0], faces)
    seen = jax.vmap(_aperture, (None, None, None, 0), out_axes=2)(
        z[:, 0], r[:, 0], slope, k)
    seen = jnp.where(z[..., None] > faces, mu[:, None]*seen, cap[..., None])
    # A ray seeing an earlier face sees every later face along that path.
    # Enforce this nesting even at widely different floating-point scales.
    seen = jnp.minimum(seen, cap[..., None])
    seen = jax.lax.associative_scan(jnp.minimum, seen, axis=2, reverse=True)
    cross = jnp.minimum(seen[1:], common[..., None])
    caps = jnp.maximum(0., jnp.diff(seen, axis=2, prepend=0., append=cap[..., None]))
    through = jnp.diff(cross, axis=2, prepend=0., append=common[..., None])
    return caps, jnp.clip(through, 0., jnp.minimum(caps[:-1], caps[1:]))


def _angles(n, z, r, radius, xp):
    """Quadrature in x = sqrt(1-mu), resolving the distant stellar disk."""
    def interval(count, a, b):
        nodes, weights = np.polynomial.legendre.leggauss(count)
        return a+(b-a)*(nodes+1)/2, (b-a)*weights/2

    x, w = interval(n, 0., 1.)
    if radius is not None and n >= 6:
        # A distant, compact source can disappear between angular nodes.
        # Place a boundary at the largest inclination connecting the disks.
        i = xp.searchsorted(z[:, 0], radius)
        angle = xp.arctan2(r[-1, 0]+r[i, 0], z[-1, 0]-radius)
        split = xp.sqrt(2.)*xp.sin(angle/2)
        count = max(3, n//3)
        # Resolve the wider beams reaching intermediate heights too.
        bands = min(4, (n-count)//3)
        knots = split**np.linspace(1., 0., bands+1)
        intervals = [interval(count, 0., split)]
        for j in range(bands):
            size = (n-count+j)//bands
            intervals.append(interval(size, knots[j], knots[j+1]))
        near_x, near_w = (xp.concatenate(t) for t in zip(*intervals))
        x = xp.where(split < count/n, near_x, x)
        w = xp.where(split < count/n, near_w, w)
    mu = xp.asarray(1-x*x)
    return mu, xp.asarray(x*w), x*xp.sqrt(2-x*x)/mu


def geometry(edges, area, volume, n=16, *, radius=None, faces=None, mirror=False, xp=np):
    """Connect circular faces by frusta and conserve each cell volume.

    The stellar radius and any additional marked faces must be in edges.
    Disk overlaps give the projected areas visible through these faces.
    """
    z = xp.asarray(edges, dtype=float)[:, None]
    area = xp.asarray(area)[:, None]
    volume = xp.asarray(volume)
    r = xp.sqrt(area/xp.pi)
    mu, weight, slope = _angles(n, z, r, radius, xp)
    a, b = r[:-1], r[1:]
    d = xp.diff(z, axis=0)*slope
    cap = mu*area
    common = xp.minimum(mu*overlap(a, b, d, xp), xp.minimum(cap[:-1], cap[1:]))

    # Projection of the hull of two offset disks beyond the larger disk.
    angle = xp.arccos(xp.minimum(1., abs(a-b)/xp.where(d > 0., d, 1.)))
    extra = mu*(a+b)*(d*xp.sin(angle)-abs(a-b)*angle)
    wall = xp.maximum(0., extra-(xp.minimum(cap[:-1], cap[1:])-common))

    twin = None
    if radius is None and faces is None and not mirror:
        cap, through = cap[..., None], common[..., None]
    else:
        marks = xp.asarray([] if faces is None else faces)
        if radius is not None:
            marks = xp.append(marks, radius)
        marks = xp.sort(marks)
        if mirror:
            # Trace from -z_max to +z_max. A ray retains its first
            # visible disk on the far side when it crosses the plane.
            def both(x):
                return xp.concatenate((x[:0:-1], x))
            k = len(z)-1
            height = xp.concatenate((-z[:0:-1], z))
            marks = xp.concatenate((-marks[::-1], xp.zeros(1), marks))
            shared = xp.concatenate((common[::-1], common))
            ends, links = map(xp.asarray, _visible(height, both(r), mu, slope,
                                                   both(cap), shared, marks))
            twin = ends[k::-1], links[:k][::-1]
            cap, through = ends[k:], links[k:]
        else:
            cap, through = map(xp.asarray, _visible(z, r, mu, slope, cap, common, marks))

    # Through lengths are h/mu on a frustum. Give all other rays
    # their common mean length, rescaling both for a curved area law.
    full = mu*(area[:-1]+xp.pi*a*b+area[1:])/3
    long = volume[:, None]/xp.where(full > 0., full, 1.)
    rest = ((cap[:-1]-through)+(cap[1:]-through)).sum(-1)+wall
    short = long*xp.clip((full-through.sum(-1))/xp.where(rest > 0., rest, 1.), 0., 1.)
    return Paths(mu, weight, cap, through, wall, xp.stack((long, short), axis=-1),
                 volume, faces=faces, twin=twin)


@partial(jax.jit, static_argnames=("model", "n"))
def paths(grid, model, n, faces=None):
    """Split a straddling cell at the stellar surface, also on moving grids."""
    source = rays.split(grid, model.R, geometry=model, faces=faces)
    volume = grid.volume[source.parent]*source.fraction
    p = geometry(source.edge, model.area(source.edge, jnp), volume, n,
                 radius=model.R, faces=faces, mirror=isinstance(model, Disk) and model.mirror,
                 xp=jnp)
    return p._replace(source=source)


def _faces(paths, reverse):
    ends, links = paths.twin if reverse and paths.twin is not None else (paths.cap, paths.through)
    start, end = (ends[1:], ends[:-1]) if reverse else (ends[:-1], ends[1:])
    return start, end, links


def _segments(through, to_face, to_wall):
    """Keep through rays by mark and the shorter rays by destination."""
    area = jnp.concatenate((through, to_face[..., None], to_wall[..., None]), axis=-1)
    chord = np.array([0]*through.shape[-1] + [1, 1])
    return area, chord


def subdivide(paths, target, max_pieces):
    """Split fixed chords from each beam's inlet at intervals of c * target.

    The last piece can be shorter. If more than max_pieces are needed,
    use max_pieces equal lengths. Zero lengths fill unused slots.
    """
    if np.ndim(target) or np.asarray(target).dtype.kind not in "iuf" or not 0. < target < np.inf:
        raise ValueError("The target light travel time must be finite and positive [s]")
    if (isinstance(max_pieces, (bool, np.bool_)) or not isinstance(max_pieces, (int, np.integer))
            or max_pieces < 1):
        raise ValueError("max_pieces must be a positive integer")
    length = paths.length[:, None]
    width = jnp.minimum(length, jnp.maximum(rays.C*float(target), length/max_pieces))
    index = jnp.arange(max_pieces)[None, :, None, None]
    pieces = jnp.clip(length-index*width, 0., width)
    return paths._replace(pieces=pieces, target=float(target))


def isotropic(paths, background):
    """Inward and outward photon counts for an unattenuated isotropic sky.

    Each array has axes (radiation cell, angle, path, photon group).
    Subdivided chords add a piece axis immediately after the cell.
    The last two paths go from the wall to a face and out to the wall.
    """
    sky = 4*jnp.pi*paths.weight[:, None]*background

    def counts(reverse):
        start, end, through = _faces(paths, reverse)
        area, chord = _segments(through, (end-through).sum(-1),
                                (start-through).sum(-1)+paths.wall)
        if paths.pieces is None:
            volume = area*paths.length[..., chord]
        else:
            volume = area[:, None]*paths.pieces[..., chord]
        return volume[..., None]*(sky[:, None]/rays.C)

    return counts(True), counts(False)


def inventory(stored):
    """Total photons in flight per group in one lobe."""
    down, up = stored
    return (up+down).sum(axis=tuple(range(up.ndim-1)))


def momentum(paths, stored):
    """Signed axial count per group. Multiply by photon energy / c for momentum."""
    down, up = stored
    axes = (0, 2) if paths.pieces is None else (0, 1, 3)
    return paths.mu @ (up-down).sum(axis=axes)


def _cross_pieces(pieces, chord, k, inlet, per_cm, previous, dt):
    """Advance the inlet along each chord, adding the photon paths in cm/s."""
    def cross(state, piece):
        beam, path = state
        length, old = piece
        coeff = rays.weights(length[..., None]*k)
        ds = length[:, chord, None]
        out, mean, count = rays.segment(ds, k, beam, ds*per_cm, old, dt,
                                        tuple(x[:, chord] for x in coeff))
        return (out, path+(ds*mean).sum(1)), count

    start = inlet, jnp.zeros_like(inlet[:, 0])
    (out, path), count = jax.lax.scan(cross, start, (pieces, previous))
    return out, path, count


@jax.jit
def transport(paths, opacity, emitted, background, stored=None, dt=None):
    """Return scalar and axial photon paths, boundary rates and incident light.

    opacity [cm^-1] and emitted [photons/s] include all carriers per
    cell and group. The same isotropic background [cm^-2 s^-1 sr^-1]
    enters all exterior surfaces. At a symmetry plane, the outgoing
    beam supplies the incoming intensity from a twin lobe.
    For a fixed grid, pass stored counts and dt [s] to include travel
    time. See docs/radhydro-tube.md for the pulse broadening error.
    """
    mu, weight = paths.mu, paths.weight
    sky = 4*jnp.pi*weight[:, None]*background
    cap = paths.cap
    pieces = None if stored is None else paths.pieces
    # Both sweeps use the same optical depths. Limit the cache to 96 MiB.
    coeff = None
    if pieces is None and paths.length.size*opacity.shape[1] <= 2**22:
        coeff = rays.weights(paths.length[..., None]*opacity[:, None, None, :])
    layers = paths.wall, paths.length, paths.volume, opacity, emitted, coeff, pieces

    def cross(beam, layer):
        start, end, through, wall, length, volume, k, photons, coeff, pieces, previous = layer
        leave, enter = start-through, end-through
        a, b = leave.sum(-1), enter.sum(-1)
        # Angular photon rates per projected area, for through and side paths.
        ds = length[..., None]
        source = weight[:, None, None]*photons/jnp.where(volume > 0., volume, 1.)
        if pieces is None:
            born = ds*source
            p, e, local = rays.weights(ds*k) if coeff is None else coeff
        if previous is not None:
            area, chord = _segments(through, b, a+wall)
            spill = (leave[..., None]*beam).sum(1)
            side = jnp.stack((b[:, None]*sky, spill+wall[:, None]*sky), axis=1)
            inlet = jnp.concatenate((through[..., None]*beam, side), axis=1)
            if pieces is None:
                out, mean, count = rays.segment(
                    ds[:, chord], k, inlet, born[:, chord]*area[..., None], previous, dt,
                    tuple(x[:, chord] for x in (p, e, local)))
                path = (ds[:, chord]*mean).sum(1)
            else:
                out, path, count = _cross_pieces(
                    pieces, chord, k, inlet, source*area[..., None], previous, dt)
            # Only the wall-to-face beam is shared across marked apertures.
            share = enter/jnp.where(b > 0., b, 1.)[:, None]
            outgoing = out[:, :-2]+share[..., None]*out[:, -2:-1]
            intensity = outgoing/jnp.where(end > 0., end, 1.)[..., None]
            escape = out[:, -1]
            return intensity, (path.sum(0), mu @ path, escape.sum(0), mu @ escape, count)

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
        return intensity, (path.sum(0), mu @ path, escape.sum(0), mu @ escape, None)

    def sweep(reverse, initial, previous):
        beam, (path, flux, side, impulse, count) = jax.lax.scan(
            cross, initial, (*_faces(paths, reverse), *layers, previous), reverse=reverse)
        face = (beam*cap[0 if reverse else -1, ..., None]).sum(1)
        return path, flux, face, side.sum(0), impulse.sum(0), beam, count

    initial = jnp.broadcast_to(sky[:, None], (len(mu), cap.shape[-1], sky.shape[-1]))
    inward, outward = (None, None) if stored is None else stored
    down, back, base, left, minus, beam, inward = sweep(True, initial, inward)
    up, forward, top, right, plus, _, outward = sweep(
        False, initial if paths.twin is None else beam, outward)
    flux = forward-back
    sides = left+right
    surface = ((cap[:-1]-paths.through)+(cap[1:]-paths.through)).sum(-1)+2*paths.wall
    lower, upper = base.sum(0), top.sum(0)
    exterior = (cap[0]+cap[-1]).sum(-1)
    impulse = (mu @ top + plus) - (mu @ base + minus)
    crossing = ()
    if paths.twin is not None:
        lower = jnp.zeros_like(lower)
        exterior = cap[-1].sum(-1)
        # The missing background at the base leaves a net downward input.
        impulse = mu @ top + plus - minus + (mu*cap[0].sum(-1)) @ sky
        # Equal numbers cross each way. Both contribute to axial pressure.
        crossing = (-2*(mu @ base),)
    boundary = jnp.stack((lower, upper, sides, impulse, (opacity*flux).sum(0), *crossing))
    counts = None if stored is None else (inward, outward)
    light = rays.Light(up+down, flux, lower+upper+sides, counts, boundary)
    incoming = (exterior + surface.sum(0)) @ sky
    return light, incoming


def stellar_transport(paths, opacity, stars, wind, background, stored=None, dt=None):
    g = paths.source
    emitted = g.stars[:, None]*stars + g.fraction[:, None]*wind[g.parent]
    light, incoming = transport(paths, opacity[g.parent], emitted, background, stored, dt)
    def join(x):
        return jnp.zeros_like(opacity).at[g.parent].add(x)
    return light._replace(path=join(light.path), radial=join(light.radial)), incoming
