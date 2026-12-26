"""Pencil beams through a snapshot of the spherical wind."""

import jax
import jax.numpy as jnp
import numpy as np

from . import charge, rays
from .advance import forcing


def lengths(grid, impact):
    """Path length [cm] in each shell on one side of an observer's ray."""
    b = np.atleast_1d(np.asarray(impact, float))
    if b.ndim != 1 or not np.all(np.isfinite(b) & (b >= 0.)):
        raise ValueError("Need nonnegative impact parameters in cm")
    r = np.asarray(grid.edge)[:, None]
    return np.diff(np.sqrt(np.maximum((r-b)*(r+b), 0.)), axis=0)


def columns(wind, state, impact):
    """Column density [cm^-2], indexed by sightline and ionic stage.

    A background sightline crosses both sides of each shell. For a point
    source at the center use half the b=0 column. The screen is excluded.
    """
    g, net = wind.grid(state), wind.inputs.plasma
    distance = lengths(g, impact)
    density = np.asarray(state.ions*net.weight/g.volume[:, None])
    return 2*distance.T @ density


@jax.jit
def _intensity(distance, k, stars, wind, sky):
    """Integrate dI/ds = -k I + j along both halves of the pencil beam."""
    z = jnp.zeros((distance.shape[1], len(sky)))
    incident = jnp.stack((z, z, z+sky))
    layers = distance, k, stars, wind

    def cross(beam, shell):
        ds, opacity, source, light = shell
        emission = jnp.stack((source, light, jnp.zeros_like(light)))/(4*jnp.pi)
        transmit, extent, _ = rays.weights(ds[:, None]*opacity)
        new = transmit*beam + extent*ds[:, None]*emission[:, None, :]
        return new, None

    far, _ = jax.lax.scan(cross, incident, layers, reverse=True)
    near, _ = jax.lax.scan(cross, far, layers)
    return near


def intensity(wind, state, impact):
    """Instantaneous emerging intensity [photons/cm²/s/sr] by origin.

    Each of stars, wind and background has shape (sightlines, groups).
    The transfer through this snapshot uses no retardation. Wind emission
    is included even when its feedback was disabled. An independent CIE
    cooling curve defines no spectrum, so that option is excluded.
    """
    p = wind.inputs
    if p.curve is not None:
        raise ValueError("A bolometric cooling curve does not specify a spectrum")
    net, g = p.plasma, wind.grid(state)
    q = wind.profile(state)
    n = state.ions*net.weight/g.volume[:, None]
    opacity = n @ net.sigma
    if p.screen is not None:
        opacity = opacity + p.screen
    _, _, stars = forcing(p.history, state.time)
    sources = (g.source/g.volume)[:, None]*stars
    at = charge.interval(net.logT, q["temperature"])
    emitted = charge.spectrum(net, at, n*q["ne"][:, None])
    if p.mesh is not None:
        sub = rays.split(g, p.mesh.source)
        volume = g.volume[sub.parent]*sub.fraction
        source = sub.stars/jnp.where(volume > 0., volume, 1.)
        sources = source[:, None]*stars
        opacity, emitted = opacity[sub.parent], emitted[sub.parent]
        g = sub
    result = _intensity(lengths(g, impact), opacity, sources, emitted, p.background)
    return dict(zip(("stars", "wind", "background"), np.asarray(result)))
