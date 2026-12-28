"""Place or move mass layers to resolve the illuminated surfaces of clouds."""

from copy import copy
from dataclasses import replace
from typing import NamedTuple

import jax
import numpy as np

from . import lyman_werner as lw, matter


class Fronts(NamedTuple):
    """Ionized depth, molecular depth and LW dust mean path in H nuclei/cm²."""
    ionized: float
    molecular: float
    width: float


def estimate(nH, ion_flux, lw_flux, alpha_b, formation, ion_dust, lw_dust):
    """Use nH in cm⁻³, photon fluxes in cm⁻² s⁻¹, rates in cm³/s and dust in cm²/H.

    Add a dusty case B Strömgren column to the thick H I envelope
    (https://arxiv.org/abs/1404.5042). Weight dust absorption by photon flux.
    Zero formation gives infinite molecular depth. Zero LW dust gives infinite width.
    """
    args = np.array([nH, ion_flux, lw_flux, alpha_b, formation, ion_dust, lw_dust], float)
    if (args.ndim != 1 or not np.isfinite(args).all() or np.any(args < 0)
            or nH == 0 or alpha_b == 0):
        raise ValueError("Need positive nH and alpha_b and finite nonnegative inputs")
    nH, ion_flux, lw_flux, alpha_b, formation, ion_dust, lw_dust = args

    def column(photons, rate, dust):
        clear = photons / (rate * nH)
        return np.log1p(dust * clear) / dust if dust else clear

    ion = column(ion_flux, alpha_b, ion_dust)
    width = 1. / lw_dust if lw_dust else np.inf
    if not formation:
        return Fronts(ion, np.inf, width)
    weight, sigma = lw.subgroups()
    active = sigma > 0  # omit the transparent part of the LW band
    share = weight[active] @ (sigma[active] / (sigma[active] + 2. * lw_dust))
    photons = lw_flux * np.exp(-lw_dust * ion) * share * lw.YIELD
    return Fronts(ion, ion + column(photons, formation, lw_dust), width)


def cuts(fronts, column, count, *, start=0.):
    """Return count+1 edges from start to column (H nuclei/cm² inward from the face)."""
    ion, mol, width = fronts
    if (not 0 <= start < column < np.inf or not 0 <= ion <= mol or not np.isfinite(ion)
            or not width > 0 or not isinstance(count, (int, np.integer)) or count < 1):
        raise ValueError("Check front depths, width, column, start and zone count")

    def coordinate(x):
        # Sample the ionization front and its tail, then the onset of H₂ shielding.
        y = x/column
        if 0. < ion <= 2.*column:
            y = np.arctan(2. * (x/ion - 1.)) + .5*np.log1p(x/ion)
        if ion < mol < np.inf and np.isfinite(width):
            y = y + .5*np.pi*np.tanh(.5 * (1. + (x-mol)/width))
        return y

    target = np.linspace(coordinate(start), coordinate(column), count+1)[1:-1]
    lo, hi = np.full_like(target, start), np.full_like(target, column)
    for _ in range(64):
        mid = lo + .5*(hi-lo)
        left = coordinate(mid) < target
        lo[left], hi[~left] = mid[left], mid[~left]
    edges = np.r_[start, mid, column]
    if not np.all(np.diff(edges) > 0):
        raise ValueError("Layer spacing is below numerical precision")
    return edges


def _layers(fronts, count, depth, radius, mass, skin, minimum):
    """All three grids run from center to surface. Depth decreases outward."""
    if not 0. <= skin < 1. or (skin and skin < minimum):
        raise ValueError("Reserve zero skin or a mass fraction between minimum and one")
    inner = count - int(skin > 0.)
    if not 0. < inner*minimum < 1.-skin:
        raise ValueError("Need positive layer masses and room inside the skin")
    volume = radius**3
    r = np.cbrt(np.interp(1.-skin, mass, volume))
    start = np.interp(r, radius, depth)
    # A trace proton population in cold gas need not attract the
    # entire grid to an unresolved ionization front.
    shallow = np.cbrt(np.interp(1.-minimum, mass, volume))
    resolution = np.interp(shallow, radius, depth)
    ion, mol, width = fronts
    if 0. < ion < resolution and mol >= ion:
        fronts = Fronts(0., mol, width)
    columns = cuts(fronts, depth[0], inner, start=start)
    r = np.interp(columns[::-1], depth[::-1], radius[::-1])
    # Piecewise constant density makes enclosed mass linear in r³.
    weights = np.diff(np.interp(r**3, volume, mass))
    excess = np.maximum(weights-minimum, 0.)
    weights = minimum+(1.-skin-inner*minimum)*excess/excess.sum()
    return tuple(weights) + ((skin,) if skin else ())


def layers(fronts, column, count, *, skin=0., minimum=1.e-6):
    """Mass fractions for Medium.layers, center first, for a uniform sphere.

    column is the radial H nuclei column [cm⁻²] from surface to center.
    For exchange through a prescribed skin, reserve its mass fraction as
    the last of count layers. minimum bounds each mass fraction.
    """
    edges = np.array([0., 1.])
    return _layers(fronts, count, column*edges[::-1], edges, edges, skin, minimum)


def adapt(wind, state, cell, stream=0, *, width, minimum=1.e-6, refine=False):
    """Refocus the shared grid on one occupied cloud. Return a wind and state.

    Approximate the front depths by the H⁺ and unpaired radial columns.
    They coincide with sharp fronts if atoms separate a fully molecular
    core from a fully ionized surface. width [cm⁻²] sets the depth
    sampled near the molecular front. Preserve any exchanging skin.
    refine=True also keeps every old boundary, up to 2*n-1 layers
    in total. Splitting alone preserves local temperatures and charges.
    """
    model = wind.options.medium
    if model is None or model.molecular is None:
        raise ValueError("Select a molecular cloud wind")
    q = wind.phases(state)
    streams, cells = q["cloud_radius"].shape
    if not (0 <= stream < streams and 0 <= cell < cells):
        raise ValueError("Choose an existing cloud stream and cell")
    n = len(model.layers)
    select = (cell, slice(1+n*stream, 1+n*(stream+1)))
    if not np.all(q["mass"][select] > 0.):
        raise ValueError("Choose an occupied cloud stream and cell")
    mass = np.r_[0., np.cumsum(model.layers)]
    rho = q["density"][select]
    volume = np.r_[0., np.cumsum(model.layers/rho)]
    radius = np.cbrt(volume/volume[-1])
    path = q["cloud_radius"][stream, cell]*np.diff(radius)
    depth = np.r_[np.cumsum((q["nH"][select]*path)[::-1])[::-1], 0.]
    atoms = rho*path*float(wind.inputs.plasma.nuclei[0])
    neutral, ionized = atoms @ q["fractions"][select][:, :2]
    fronts = Fronts(ionized, neutral+ionized, width)
    skin = model.exchange_depth if model.exchange_depth < 1. else 0.
    weights = _layers(fronts, n, depth, radius, mass, skin, minimum)
    if refine:
        edges = np.cumsum(weights)[:-1]
        nearest = np.min(abs(edges[:, None]-mass), axis=1)
        extra = edges[nearest >= minimum]
        if not len(extra):
            return wind, state
        weights = np.diff(np.sort(np.r_[mass, extra]))
        if skin:
            weights[-1] = skin
    return remap(wind, state, weights)


def _overlap(old, new):
    """Fraction of each old layer's inventory entering each new one."""
    def edges(weights):
        m = np.r_[0., np.cumsum(weights, dtype=np.longdouble)]
        return m/m[-1]
    a, b = edges(old), edges(new)[:, None]
    width = np.minimum(a[1:], b[1:])-np.maximum(a[:-1], b[:-1])
    return np.asarray(np.maximum(width, 0.)/np.diff(a), float)


def _normalized(weights):
    """Keep a saved grid unchanged when Medium normalizes it again."""
    w = np.array(weights)
    for i in w.argsort()[::-1]:
        error = 1.-w.sum()
        if error == 0.:
            break
        w[i] += error
        if w.sum() != 1.:
            w[i] -= .5*error
    if w.sum() != 1.:
        raise ValueError("Choose better conditioned layer masses")
    return tuple(w)


def remap(wind, state, weights):
    """Conservatively change the mass layers in every cloud at this time.

    Return a new Wind and state. Between updates the grid is fixed.
    It uses one set of mass fractions, center first, across all cells
    and streams. Changing weights triggers a fresh JAX compilation.
    Keep the outer fraction unchanged for a prescribed exchange skin.
    """
    model = wind.options.medium
    if model is None or model.clouds is None:
        raise ValueError("Need cloud streams to change layers")
    old = np.asarray(model.layers)
    target = replace(model, layers=weights)
    new = np.asarray(target.layers)
    if np.array_equal(new, old):
        return wind, state
    if min(old.min(), new.min()) < 1.e-12:
        raise ValueError("Layer masses are too small for conservative remapping")
    if new.sum() != 1.:
        target = replace(target, layers=_normalized(new))
        new = np.asarray(target.layers)

    if target.exchange_depth < 1.:
        # Do not mix a trace species through the skin by roundoff.
        overlap = np.zeros((len(new), len(old)))
        overlap[:-1, :-1] = _overlap(old[:-1], new[:-1])
        overlap[-1, -1] = 1.
    else:
        overlap = _overlap(old, new)
    e = state.medium
    cold = np.asarray(e.cold)
    record = matter.layers(cold[..., 5:], old)
    carried = (overlap @ record).reshape(*cold.shape[:2], -1)
    fields = dict(cold=np.concatenate((cold[..., :5], carried), axis=-1))
    for name in ("cloud_V", "cloud_K"):
        value = getattr(e, name)
        if value is not None:
            fields[name] = np.asarray(value) @ overlap.T
    # Last-step photon fluxes are intensive. Event and power rates are
    # extensive. The next implicit solve replaces both estimates.
    average = overlap*old[None, :]/new[:, None]
    fields["flux"] = matter.flatten(average @ matter.streams(np.asarray(e.flux), old))
    if e.h2_rate is not None:
        hot, cold = np.asarray(e.h2_rate[:, :1]), np.asarray(e.h2_rate[:, 1:])
        mapped = matter.flatten(overlap @ matter.streams(cold, old))
        fields["h2_rate"] = np.concatenate((hot, mapped), axis=1)

    result = copy(wind)
    result.options = replace(wind.options, medium=target)
    result.__dict__.pop("_solver_digest", None)
    return result, state._replace(medium=e._replace(**jax.device_put(fields)))
