"""Pencil beams through a snapshot of the wind."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import charge, coupling, irradiance, matter, rays, scattered, tube
from .advance import forcing
from .projection import CircularLobe


def _check_view(grid, view):
    if getattr(grid, "moment", None) is not None:
        if not isinstance(view, CircularLobe):
            raise ValueError("Tube sightlines require an explicit CircularLobe view and (x, y) sky points")
    elif view is not None:
        raise ValueError("Use impact parameters for spherical shells")


def lengths(grid, impact):
    """Path length [cm] in each shell on one side of an observer's ray."""
    _check_view(grid, None)
    b = np.atleast_1d(np.asarray(impact, float))
    if b.ndim != 1 or not np.all(np.isfinite(b) & (b >= 0.)):
        raise ValueError("Need nonnegative impact parameters in cm")
    r = np.asarray(grid.edge)[:, None]
    return np.diff(np.sqrt(np.maximum((r-b)*(r+b), 0.)), axis=0)


def columns(wind, state, impact, *, view=None, by_phase=False):
    """Column density [cm^-2], indexed by sightline and ionic stage.

    For spheres a background sightline crosses both sides of each shell.
    For a central point source use half the b=0 column. For tubes supply
    (x, y) sky points in cm and view=CircularLobe(...). Only that lobe
    contributes. The screen is excluded. For clouds this is the mean
    column over sightlines. Set by_phase=True for a middle phase axis.
    With molecular chemistry the last column is H₂ molecules per cm².
    """
    g, net = wind.grid(state), wind.inputs.plasma
    _check_view(g, view)
    distance = 2*lengths(g, impact).T if view is None else view.paths(g, impact)[0]
    population = state.ions[:, None]
    if state.medium is not None:
        cold = matter.layers(state.medium.cold[..., 5:], wind.options.medium.layers)
        population = jnp.concatenate((population, matter.flatten(cold[..., :len(net.weight)])), 1)
    density = np.asarray(population*net.weight/g.volume[:, None, None])
    if by_phase:
        return np.einsum("rn,npi->rpi", distance, density)
    return distance @ density.sum(axis=1)


def _ensemble(p, options, g, state, stars):
    """Effective opacity and emissivity including gas and dust in clumps."""
    options = replace(options, self_light=True)
    net, model = p.plasma, options.medium
    a = matter.phases(g, state.U, state.ions, state.medium, model.layers, model.displacement)
    x = matter.fractions(net, a)
    ne, T = matter.thermal(net, a, x)
    fixed = irradiance.optics(p, model, a, state.medium)
    source = irradiance.sources(p, options, g, a, state.medium, fixed,
                                x.reshape(-1, len(net.weight)), ne.ravel(),
                                charge.interval(net.logT, T.ravel()))
    diffuse = None
    if model.scattering:
        chords = p.chords
        if p.mesh is not None and options.geometry is not None:
            chords = tube.paths(g, options.geometry, len(chords.mu), chords.faces)
        elif p.mesh is not None:
            split = rays.split(g, p.mesh.source)
            chords = rays.geometry(split.edge, p.mesh.annuli), split
        flux, *_, budget = scattered.solve(
            p, options, g, chords, a, fixed, source, 0., stars, None, None)
        if not budget.error <= options.field_tol:
            raise ValueError("Scattered light did not converge in this snapshot")
        diffuse = (source.eta*fixed[-1]*flux).sum(1)/g.volume[:, None]
    return source.opacity, source.wind/g.volume[:, None], diffuse


@partial(jax.jit, static_argnames=("reverse",))
def _intensity(distance, k, stars, wind, sky, reverse=None, diffuse=None):
    """Integrate dI/ds = -k I + j through one lobe or both halves of a sphere."""
    sources = (stars, wind, jnp.zeros_like(wind))
    if diffuse is not None:
        sources += (diffuse,)
    incident = jnp.zeros((len(sources), distance.shape[1], len(sky))).at[2].set(sky)
    layers = distance, k, sources

    def cross(beam, shell):
        ds, opacity, source = shell
        emission = jnp.stack(source)/(4*jnp.pi)
        transmit, extent, _ = rays.weights(ds[:, None]*opacity)
        new = transmit*beam + extent*ds[:, None]*emission[:, None, :]
        return new, None

    if reverse is not None:
        return jax.lax.scan(cross, incident, layers, reverse=reverse)[0]
    far, _ = jax.lax.scan(cross, incident, layers, reverse=True)
    near, _ = jax.lax.scan(cross, far, layers)
    return near


def intensity(wind, state, impact, *, view=None, transmission=False, subgroups=False):
    """Instantaneous emerging intensity [photons/cm²/s/sr] by origin.

    Each of stars, wind and background has shape (sightlines, groups).
    With scattering, the extra 'scattered' term is the isotropized part.
    The other terms include the exactly forward fraction. This approximation
    can give large errors for a narrow beam or a scattered-light image.
    The transfer through this snapshot uses no retardation. Wind emission
    is included even when its feedback was disabled. An independent CIE
    cooling curve defines no spectrum, so that option is excluded. For
    a tube use (x, y) in cm and view=CircularLobe(...), as in columns.
    Set transmission=True to include the fraction of incident light
    reaching the observer. Molecular LW bands assume unfiltered incident
    light. To combine lobes with aligned lines, ask for subgroups=True
    and apply transmission before summing each band. The mapping to the
    input grid is wind.inputs.medium.molecular.parent.
    """
    p = wind.inputs._replace(background=wind.background(state.time))
    if p.curve is not None:
        raise ValueError("A bolometric cooling curve does not specify a spectrum")
    net, g = p.plasma, wind.grid(state)
    _check_view(g, view)
    q = wind.profile(state)
    n = state.ions*net.weight/g.volume[:, None]
    opacity = n @ net.sigma
    if p.screen is not None:
        opacity = opacity + p.screen
    _, _, stars = forcing(p.history, state.time)
    groups = None if p.medium is None else p.medium.molecular
    sky = p.background
    if groups is not None:
        stars, sky = groups.split(stars), groups.split(sky)
    at = charge.interval(net.logT, q["temperature"])
    emitted = coupling.emission(net, at, n*q["ne"][:, None], n)
    diffuse = None
    if state.medium is not None:
        opacity, emitted, diffuse = _ensemble(p, wind.options, g, state, stars)
    reverse = None
    parent = slice(None)
    if view is not None:
        ds, parent, source = view._stellar_paths(g, impact, wind.geometry.R)
        opacity, emitted = opacity[parent], emitted[parent]
        reverse = bool(view.mu > 0.)
    elif p.mesh is not None:
        sub = rays.split(g, p.mesh.source)
        volume = g.volume[sub.parent]*sub.fraction
        source = sub.stars/jnp.where(volume > 0., volume, 1.)
        opacity, emitted = opacity[sub.parent], emitted[sub.parent]
        parent = sub.parent
        ds = lengths(sub, impact)
    else:
        ds, source = lengths(g, impact), g.source/g.volume
    result = _intensity(ds, opacity, source[:, None]*stars, emitted, sky, reverse=reverse,
                        diffuse=None if diffuse is None else diffuse[parent])
    if groups is not None and not subgroups:
        result = groups.join(result, len(net.photon))
    result = dict(zip(("stars", "wind", "background", "scattered"), np.asarray(result)))
    if transmission:
        depth = np.asarray(ds).T @ np.asarray(opacity)
        transmitted = np.exp(-depth if view is not None else -2*depth)
        if groups is not None and not subgroups:
            transmitted = np.asarray(groups.join(transmitted*groups.weight, len(net.photon)))
        result["transmission"] = transmitted
    return result
