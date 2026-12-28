"""Instantaneous spectra and columns of a spherical, single-phase halo.

Use the same per-ion plasma table as in the evolution. This calculation
has an isotropic sky, an empty transparent center and no stellar source,
screen, scattering or light-travel delay.
"""

from types import SimpleNamespace

import jax
import numpy as np

from rincewind import radial
from rincewind.radhydro import charge, coupling, exchange, observing, rays


@jax.jit
def _emission(plasma, number, temperature, ne, volume):
    at = charge.interval(plasma.logT, temperature)
    pairs = number * (volume * ne)[:, None]
    photons = coupling.emission(plasma, at, pairs, number, volume)
    power = (pairs * charge.linear(plasma.power, at)).sum(axis=1)
    power += volume * coupling.neutral_loss(plasma, at, number, ne)
    if plasma.exchange is not None:
        _, _, prompt = exchange.reactions(plasma.exchange, number, at)
        power += volume * prompt
    return photons, power


def observe(edge, number, temperature, ne, plasma, background, impact_cm, *,
            annuli=None, self_light=True):
    """Return NumPy arrays for one snapshot. Use cgs units throughout.

    edge contains shell faces. number[shell, ion] is the actual ion
    density, e.g. rho[:, None] * fractions * plasma.weight. Supply T
    and n_e per shell and the incident photon intensity per group per
    steradian. Use the same cooling spectrum and thermal charge exchange
    rates and yields as in the evolution.

    column[b, ion] crosses both halves of the halo. For ion i the
    contributions from individual shells are length_cm * number[:, i].
    For a central source halve the b=0 column. annuli gives the separate
    sky grid for radiative transfer. It defaults to all shell tangencies
    plus zero. Refine this grid to test the angular accuracy.

    emitted and escaping power are indexed by *emitting* shell and group.
    Absorbed power and scalar photon flux are indexed by *receiving*
    shell and group. Incident, transmitted and net power are totals per
    group. Net is the change relative to a blank sky and can be negative.
    The bolometric remainder outside the groups escapes freely.

    With self_light=False, gas photons leave without interacting. Their
    intrinsic power still enters the energy budget. This corresponds to
    disabling gas light during evolution. Set True to transport those
    photons in a fixed snapshot without changing its gas or ions.
    """
    edge = np.asarray(edge, float)
    if annuli is None:
        annuli = np.unique(np.r_[0., edge])
    paths = rays.chords(edge, annuli)
    volume = np.asarray(radial.volumes(edge))
    b = np.atleast_1d(np.asarray(impact_cm, float))
    length = 2 * observing.lengths(SimpleNamespace(edge=edge), b).T
    if plasma.binding[-1] < 0:
        raise ValueError("Use atomic gas without H2")
    energy = np.asarray(plasma.photon)
    number = np.asarray(number, float)
    T, ne = np.asarray(temperature, float), np.asarray(ne, float)
    sky = np.broadcast_to(np.asarray(background, float), energy.shape)
    if number.shape != (len(volume), len(plasma.weight)):
        raise ValueError("Need one density per shell and ionic stage")
    if T.shape != volume.shape or ne.shape != volume.shape or np.any(T <= 0.):
        raise ValueError("Need positive T and an electron density per shell")
    for array in (number, T, ne, sky):
        if not np.all(np.isfinite(array) & (array >= 0.)):
            raise ValueError("Densities, temperature and sky must be finite and nonnegative")

    emitted, bolometric = map(np.asarray, _emission(plasma, number, T, ne, volume))
    opacity = number @ np.asarray(plasma.sigma)
    incident = 4 * np.pi**2 * edge[-1]**2 * sky
    # Reverse each photon path. The chance to reach the surface from a
    # uniformly sampled point and direction in a shell equals the surviving
    # fraction of an isotropic sky there. A unit sky works even in dark bands.
    escape = np.ones_like(emitted)
    background_path = np.zeros_like(emitted)
    transmitted = np.zeros_like(sky)
    if self_light or sky.any():
        unit = rays.transport(paths, opacity, np.zeros_like(emitted),
                              np.ones_like(sky) / (4 * np.pi))
        if self_light:
            escape = np.asarray(unit.path) / volume[:, None]
        background_path = np.asarray(unit.path) * (4 * np.pi * sky)
        transmitted = np.asarray(unit.escaped) * (4 * np.pi * sky)

    gas_path = np.zeros_like(emitted)
    if self_light:
        gas = rays.transport(paths, opacity, emitted, np.zeros_like(sky))
        gas_path = np.asarray(gas.path)

    intrinsic = emitted * energy
    escaping = intrinsic * escape
    absorbed_background = background_path * opacity * energy
    ungrouped = bolometric - intrinsic.sum(axis=1)
    # Subtract the absorbed sky directly to avoid cancellation between
    # two large intensities in transparent bands.
    net = escaping.sum(axis=0) - absorbed_background.sum(axis=0)
    atomic_numbers = np.asarray(plasma.atomic_numbers)
    return dict(
        edge_cm=edge, b_cm=b, annuli_cm=np.asarray(annuli), length_cm=length,
        number=number, column=length @ number,
        ion_Z=atomic_numbers[np.asarray(plasma.element)],
        ion_charge=np.concatenate([np.arange(z+1) for z in atomic_numbers]),
        photon_erg=energy, self_light=np.asarray(self_light),
        intrinsic_bolometric_erg_s=bolometric, ungrouped_erg_s=ungrouped,
        emitted_erg_s=intrinsic, escaping_erg_s=escaping,
        absorbed_gas_erg_s=gas_path * opacity * energy,
        absorbed_background_erg_s=absorbed_background,
        flux_gas=gas_path / volume[:, None],
        flux_background=background_path / volume[:, None],
        incident_erg_s=incident * energy, transmitted_erg_s=transmitted * energy,
        net_erg_s=net, net_bolometric_erg_s=net.sum() + ungrouped.sum(),
    )


def covering_bounds(edge, number, threshold, aperture_cm, *, atol=1.e-5):
    """Bound the projected area fraction with column >= threshold [cm^-2].

    Supply one ionic density [cm^-3] per shell. The aperture is a centered
    disk. Only modeled gas contributes, even if the disk extends beyond it.
    The returned lower and upper bounds differ by at most atol.
    """
    edge = np.asarray(edge, float)
    number = np.asarray(number, float)
    if (edge.ndim != 1 or len(edge) < 2 or not np.isfinite(edge).all()
            or edge[0] < 0. or not np.all(np.diff(edge) > 0.)):
        raise ValueError("Need increasing finite nonnegative shell radii")
    if (number.shape != (len(edge)-1,) or not np.isfinite(number).all()
            or np.any(number < 0.)):
        raise ValueError("Need one nonnegative finite ion density per shell")
    if not (0. < threshold < np.inf and 0. < aperture_cm < np.inf and 0. < atol < 1.):
        raise ValueError("Need positive threshold, aperture and tolerance below one")

    # Each shell chord length grows up to tangency to its inner face
    # and then shrinks. Between consecutive tangencies its two endpoint
    # values bound the whole interval. Bound the *sum* without assuming
    # the total column is monotonic.
    grid = SimpleNamespace(edge=edge)
    end = min(aperture_cm, edge[-1])
    ring = np.unique(np.r_[0., edge[edge < end], end])
    lo, hi = ring[:-1], ring[1:]
    covered = 0.
    for _ in range(48):
        if len(lo)*len(number) > 2**23:
            raise ValueError("Too many ambiguous sightlines, increase atol")
        left = 2*observing.lengths(grid, lo).T
        right = 2*observing.lengths(grid, hi).T
        hit = np.minimum(left, right) @ number >= threshold
        possible = np.maximum(left, right) @ number >= threshold
        uncertain = possible & ~hit
        area = (hi-lo)*(hi+lo)/aperture_cm**2
        covered += area[hit].sum()
        width = area[uncertain].sum()
        if width <= atol:
            return covered, covered+width
        a, b = lo[uncertain], hi[uncertain]
        midpoint = (a+b)/2
        lo, hi = np.r_[a, midpoint], np.r_[midpoint, b]
    raise ValueError("Coverage did not converge, increase atol")


def column_increase_bounds(edge, before, after, threshold, *, factor=2.,
                           outside=.1, atol=1.e-9, rtol=1.e-5):
    """Where does N_after reach threshold and at least factor * N_before?

    Supply ion densities [cm^-3] on the same shell edges [cm], and a
    column threshold [cm^-2]. Exchange the two densities for decreases.
    Each returned value is a (lower, upper) pair. 'area' is the qualifying
    area divided by pi*R² for R = edge[-1]. 'outside' has the same
    normalization but excludes b/R < outside. 'radius' bounds the largest
    qualifying b/R, or zero if absent. The tolerance applies to area.
    """
    edge = np.asarray(edge, float)
    before, after = np.asarray(before, float), np.asarray(after, float)
    if (edge.ndim != 1 or edge.size < 2 or not np.isfinite(edge).all()
            or edge[0] < 0. or not np.all(np.diff(edge) > 0.)):
        raise ValueError("Need increasing finite nonnegative shell radii")
    for n in (before, after):
        if n.shape != (edge.size-1,) or not np.isfinite(n).all() or np.any(n < 0.):
            raise ValueError("Need one nonnegative finite ion density per shell")
    if not (0. < threshold < np.inf and 1. < factor < np.inf):
        raise ValueError("Need a positive column threshold and a factor above one")
    if not (0. <= outside <= 1. and 0. < atol < 1. and 0. <= rtol < 1.):
        raise ValueError("Invalid fractional radius or area tolerance")

    # Represent a shell as the difference of two solid spheres. Each
    # sphere's chord shrinks monotonically as b² grows. Bound both columns
    # of this matrix separately, allowing negative weights.
    weights = np.stack([after, after-factor*before], axis=1)
    jump = -np.diff(weights, axis=0, prepend=0., append=0.)
    coeff = 2*edge[-1]*jump
    positive, negative = np.maximum(coeff, 0.), np.minimum(coeff, 0.)
    limit = np.array([threshold, 0.])
    r2 = (edge/edge[-1])**2
    split = outside**2
    ring = np.unique([0., split, 1.])
    lo, hi = ring[:-1], ring[1:]
    covered = outer = last = 0.
    for _ in range(52):
        if len(lo)*len(edge) > 2**23:
            raise ValueError("Too many ambiguous sightlines, increase atol")
        long = np.sqrt(np.maximum(0., r2 - lo[:, None]))
        short = np.sqrt(np.maximum(0., r2 - hi[:, None]))
        lower = short @ positive + long @ negative
        upper = long @ positive + short @ negative
        hit = np.all(lower >= limit, axis=1)
        uncertain = np.all(upper >= limit, axis=1) & ~hit
        area = hi-lo
        covered += area[hit].sum()
        outer += area[hit & (lo >= split)].sum()
        last = max(last, hi[hit].max(initial=0.))
        width = area[uncertain].sum()
        if width <= atol + rtol*covered:
            far = max(last, hi[uncertain].max(initial=0.))
            return dict(area=(covered, covered+width),
                        outside=(outer, outer+area[uncertain & (lo >= split)].sum()),
                        radius=(np.sqrt(last), np.sqrt(far)))
        a, b = lo[uncertain], hi[uncertain]
        mid = (a+b)/2
        lo, hi = np.r_[a, mid], np.r_[mid, b]
    raise ValueError("Column comparison did not converge, increase atol")
