"""Spherical transport. Sum parallel rays over annuli on the sky."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import radial


C = 2.99792458e10  # speed of light [cm/s]


class Chords(NamedTuple):
    area: np.ndarray       # projected area of each annulus [cm^2]
    length: np.ndarray     # mean length in a half shell [shell, annulus, cm]
    radial: np.ndarray     # integral of |cos(theta)| over that path [cm]
    bridge: np.ndarray     # chord through an optional empty central cavity
    fraction: np.ndarray   # fraction of shell volume in this half annulus
    pieces: np.ndarray | None = None         # cm [shell, piece, annulus]
    bridge_pieces: np.ndarray | None = None  # cm [piece, annulus]
    target: float | None = None              # requested travel time per piece [s]


def piece_lengths(length, target, max_pieces):
    """Insert a piece axis after the cell. Pad shorter chords with zero lengths."""
    if np.ndim(target) or np.asarray(target).dtype.kind not in "iuf" or not 0. < target < np.inf:
        raise ValueError("The target light travel time must be finite and positive [s]")
    if (isinstance(max_pieces, (bool, np.bool_)) or not isinstance(max_pieces, (int, np.integer))
            or max_pieces < 1):
        raise ValueError("max_pieces must be a positive integer")
    length = length[:, None]
    width = jnp.minimum(length, jnp.maximum(C*float(target), length/max_pieces))
    index = jnp.arange(max_pieces).reshape((1, max_pieces) + (1,)*(length.ndim-2))
    return jnp.clip(length-index*width, 0., width)


def subdivide(paths, target, max_pieces):
    """Split fixed half-chords and the cavity at c * target from each inlet.

    The last piece can be shorter. If capped, use equal lengths instead.
    Each piece keeps its half-chord's mean radial projection.
    """
    pieces = piece_lengths(paths.length, target, max_pieces)
    bridge = piece_lengths(paths.bridge[None], target, max_pieces)[0]
    return paths._replace(pieces=pieces, bridge_pieces=bridge, target=float(target))


def source_annuli(inner, radius, outer, n):
    """Concentrate n annuli near tangency to a compact spherical source."""
    if n < 4:
        raise ValueError("Use at least four annuli or supply explicit sky radii")
    outside = n//2 if outer > radius else 0
    inside = n-outside-int(inner > 0.)
    angle = np.linspace(0., np.pi/2, inside+1)
    core = inner+(radius-inner)*np.sin(angle)
    core[-1] = radius
    if inner > 0.:
        core = np.r_[0., core]
    if not outside:
        return core
    sky = radius*np.cosh(np.linspace(0., np.arccosh(outer/radius), outside+1))
    sky[-1] = outer
    return np.r_[core, sky[1:]]


def chords(edges, annuli):
    """Average the geometry exactly within each annulus of impact parameters.

    With one annulus per shell, use annuli=edges (include zero for a cavity).
    A coarser grid is faster. Averaging lengths before exponentiating
    introduces an angular discretization error. Refine annuli to check it.
    """
    edges, annuli = np.asarray(edges, float), np.asarray(annuli, float)
    for knots in (edges, annuli):
        if (knots.ndim != 1 or len(knots) < 2 or knots[0] < 0
                or not np.isfinite(knots).all() or not np.all(np.diff(knots) > 0)):
            raise ValueError("Need increasing nonnegative radii")
    if annuli[0] != 0 or edges[-1] != annuli[-1]:
        raise ValueError("Impact parameters must cover the whole projected disk")
    return geometry(edges, annuli, np)


def geometry(edges, annuli, xp=jnp):
    """Build chords on a validated grid, including after a hydro step."""
    r = edges[:, None]
    a, b = annuli[:-1], annuli[1:]
    area = xp.pi * (b-a)*(b+a)
    # Integrate sqrt(r^2-p^2) and r-p over d(p^2), truncating at tangency.
    stop = xp.clip(r, a, b)
    overlap = (stop-a)*(stop+a)/((b-a)*(b+a))
    x = xp.sqrt(xp.maximum((r-a)*(r+a), 0.))
    y = xp.sqrt(xp.maximum((r-b)*(r+b), 0.))

    def mean(u, v):
        return (2/3)*(u*u+u*v+v*v)/xp.where(u+v > 0., u+v, 1.)

    half_chord = overlap*mean(x, y)
    # Adjacent faces may differ by one floating-point spacing near the
    # source edge. Keep roundoff from giving a negative optical depth.
    length = xp.maximum(xp.diff(half_chord, axis=0), 0.)
    moment = xp.clip(xp.diff(overlap*(r-mean(a, stop)), axis=0), 0., length)
    half = area*length
    volume = half.sum(axis=1, keepdims=True)
    # A virtual source face can coincide with a gas face.
    fraction = .5*half/xp.where(volume > 0., volume, 1.)
    return Chords(area, length, moment, 2*half_chord[0], fraction)


class SourceGrid(NamedTuple):
    edge: jax.Array
    parent: jax.Array      # gas shell containing each radiation shell
    fraction: jax.Array    # share of its parent volume
    stars: jax.Array       # share of the total stellar emission


def split(grid, radius, *, geometry=None, faces=None):
    """Insert the stellar surface and optional ray boundaries in the gas grid."""
    if faces is None:
        k = jnp.searchsorted(grid.edge, radius)
        i = jnp.arange(len(grid.edge))
        parent = i - (i >= k)
        x = jnp.concatenate((grid.edge[parent], grid.edge[-1:])).at[k].set(radius)
    else:
        x = jnp.sort(jnp.concatenate((grid.edge, jnp.atleast_1d(radius), faces)))
        parent = jnp.searchsorted(grid.edge, x[:-1], side="right")-1
        parent = jnp.minimum(parent, len(grid.volume)-1)
    volume = radial.volumes(x, geometry)
    stars = jnp.where(x[1:] <= radius, volume, 0.)
    return SourceGrid(x, parent, volume/grid.volume[parent], stars/stars.sum())


def stellar_transport(paths, split_grid, opacity, stars, wind, background, stored=None, dt=None):
    """Sweep both parts of the straddling cell and sum the absorbed light."""
    g = split_grid
    emitted = g.stars[:, None]*stars + g.fraction[:, None]*wind[g.parent]
    light = transport(paths, opacity[g.parent], emitted, background, stored, dt)
    def join(x):
        return jnp.zeros_like(opacity).at[g.parent].add(x)
    return Light(join(light.path), join(light.radial), light.escaped, light.stored)


def remap(stored, old, new, annuli):
    """Keep photons in place as gas faces move between transport steps.

    Each segment holds a constant count per unit path length. Cut the
    rays at both sets of radii and partition each donor's photons among
    the new segments. This also handles tangency and gas faces crossing
    the virtual stellar face. The sky grid and both end radii stay fixed.
    """
    x = jnp.sort(jnp.concatenate((old, new[1:-1])))
    donor = jnp.searchsorted(old, x[:-1], side="right")-1
    target = jnp.searchsorted(new, x[:-1], side="right")-1
    length = geometry(x, annuli).length
    total = jnp.zeros((len(old)-1, len(annuli)-1)).at[donor].add(length)
    share = length/jnp.where(total[donor] > 0., total[donor], 1.)

    def move(count):
        empty = jnp.zeros((len(new)-1, *count.shape[1:]), dtype=count.dtype)
        return empty.at[target].add(share[..., None]*count[donor])

    inward, outward, cavity = stored
    return move(inward), move(outward), cavity


def weights(tau):
    """Transmission and mean paths for incoming and locally emitted light."""
    loss = -jnp.expm1(-tau)
    size = abs(tau) if jnp.iscomplexobj(tau) else tau
    safe = jnp.where(size > 0., tau, 1.)
    incoming = jnp.where(size > 0., loss/safe, 1.)
    small = .5 - tau*(1/6 - tau*(1/24 - tau/120))
    if jnp.iscomplexobj(tau):
        incoming = jnp.where(size < 1.e-3, 1.-tau*small, incoming)
    local = jnp.where(size < 1.e-3, small, (1-incoming)/safe)
    return jnp.exp(-tau), incoming, local


def segment(length, k, incoming, born, previous=None, dt=None, coefficients=None):
    """Outgoing and mean rates for one radiating and absorbing segment.

    The steady source is uniform. In time-dependent transfer store one
    photon count per segment. Its change modifies both rates so that a
    flash has the exact integrated transmission at constant opacity.
    See docs/radhydro.md for the derivation and timing error.
    """
    tau = length*k
    p, e, local = weights(tau) if coefficients is None else coefficients
    out = p*incoming + e*born
    mean = e*incoming + local*born
    if previous is None:
        return out, mean, None

    span = jnp.maximum(C*dt, length)
    d = C*dt/span            # fraction of the segment swept
    h = length/span          # fraction of the step needed to fill it
    z = jnp.where(tau < 1., e-local, (e-p)/jnp.maximum(tau, 1.))
    path = z/e               # mean path fraction of an attenuated beam
    released = previous*(C/span)
    count = (1-d)*previous + (dt*h)*mean
    mean = (1-h*path)*mean + path*released
    out = (1-h)*out + h*path*born + (p/e)*released
    return out, mean, count


def isotropic(rays, background):
    """Photon inventory of an isotropic field on both halves of each ray."""
    beam = 4*np.pi*rays.area[:, None]*background
    length, bridge = rays.length, rays.bridge
    if rays.pieces is not None:
        length, bridge = rays.pieces, rays.bridge_pieces
    half = beam*length[..., None]/C
    return half, half, beam*(bridge[..., None]/C)


def inventory(stored):
    """Total number of photons in the sphere per group."""
    inward, outward, cavity = stored
    halves = (inward+outward).sum(axis=tuple(range(inward.ndim-1)))
    return halves + cavity.sum(axis=tuple(range(cavity.ndim-1)))


def _cross_pieces(pieces, length, k, inlet, born, previous, dt):
    """Weight both the birth rate and the mean intensity by piece length."""
    full = jnp.where(length > 0., length, 1.)

    def cross(state, piece):
        incoming, average = state
        width, old = piece
        ds = width[:, None]
        share = ds/full
        out, mean, count = segment(ds, k, incoming, share*born, old, dt)
        return (out, average+share*mean), count

    start = inlet, jnp.zeros_like(inlet)
    (out, mean), count = jax.lax.scan(cross, start, (pieces, previous))
    return out, mean, count


class Light(NamedTuple):
    path: jax.Array        # scalar photon path per second [cm/s]
    radial: jax.Array      # signed first angular moment [cm/s]
    escaped: jax.Array     # outgoing photons/s, including transmitted background
    stored: tuple | None   # photons on each half chord, if evolving in time
    boundary: jax.Array | None = None  # exit faces and momentum for an open lobe


@jax.jit
def transport(rays, opacity, emitted, background, stored=None, dt=None):
    """Absorptive transport with isotropic shell sources and boundary intensity.

    Opacity [1/cm] and emission [photons/s] have shape (shells, groups).
    Background [photons/cm²/s/sr] has shape (groups,). Divide paths by
    volume for scalar and radial fluxes. A hollow center transmits light
    to the opposite side. For every band, path * opacity summed over gas
    plus escape and accumulation equals emission plus incident light.
    """
    beam = (4*jnp.pi*rays.area[:, None])*background
    pieces = None if stored is None else rays.pieces
    # The two sweeps have identical optical depths. Limit the three arrays
    # to 96 MiB in float64 and recompute weights on larger grids.
    coefficients = None
    if pieces is None and rays.length.size*opacity.shape[1] <= 2**22:
        coefficients = weights(rays.length[..., None]*opacity[:, None, :])
    layers = rays.length, rays.radial, rays.fraction, opacity, emitted, coefficients, pieces

    def cross(incoming, layer):
        distance, radial, fraction, k, photons, coeff, lengths, previous = layer
        length = distance[:, None]
        born = fraction[:, None]*photons
        if lengths is None:
            outgoing, mean, count = segment(length, k, incoming, born, previous, dt, coeff)
        else:
            outgoing, mean, count = _cross_pieces(lengths, length, k, incoming, born, previous, dt)
        return outgoing, (distance @ mean, radial @ mean, count)

    inward, outward, cavity = (None, None, None) if stored is None else stored
    middle, (path_in, flux_in, a) = jax.lax.scan(cross, beam, (*layers, inward), reverse=True)
    if pieces is not None:
        middle, _, cavity = _cross_pieces(rays.bridge_pieces, rays.bridge[:, None],
                                          0., middle, 0., cavity, dt)
    elif cavity is not None:
        middle, _, cavity = segment(rays.bridge[:, None], 0., middle, 0., cavity, dt)
    out, (path_out, flux_out, b) = jax.lax.scan(cross, middle, (*layers, outward))
    counts = None if stored is None else (a, b, cavity)
    return Light(path_out+path_in, flux_out-flux_in, out.sum(axis=0), counts)
