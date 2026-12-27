"""Direct starlight along the central near-side ray of a cloudy wind."""

import numpy as np

from ..observables import snapshot
from .atoms import THRESHOLD, cross_sections, rates
from .clouds import _snapshot, cloud_transport
from .ionization import volumes
from .skins import hydrogen_transport


def _column(run, frame):
    s = snapshot(run, frame, cloud_class="all")
    # q already contains the tube gas density. Preserve cold mass and count
    # per volume in each class, hence radii, filling fractions and hits per cm.
    # Spherical shells give the point source its inverse-square dilution.
    scale = volumes(s.x) / s.volume
    column = dict(t=[s.time], edges=[s.x], q=[s.q], cloud_temperature=s.cloud_temperature,
                  cold_classes=[s.cold_U * scale[:, None]])
    if run.get("cloud_confinement", False):
        column.update(cloud_confinement=True, pressure_total=[s.cloud_pressure])
    return column


def axis_transmission(run, units, bins, stars, *, frame=-1, ionization="fixed", **options):
    """Mean transmission from an isotropic point source to the outer face.

    Supply radiation.Units, energy bin edges (eV) and the source's photon
    rates per group (photons/s over 4 pi). The central ray must stay inside
    the flow. Distributed stars and diffuse emission are unsupported.

    'fixed' accepts hot_fractions and cold_fractions as in cloud_transport
    (default collisional equilibrium). For fixed fractions the radial
    mapping is exact within the Poisson cloud model. 'hydrogen' uses the
    mean radial field for stationary H balance, with hydrogen_transport's
    order, rtol, maxiter, dark_start and cold_recombination options.

    Return energy (eV), cloud covering probability and emitted_per_sr and
    transmitted_per_sr (photons/s/sr per group). These describe one direction.
    A tube does not determine the total stellar escape from a galaxy.
    """
    if np.ndim(stars) != 1:
        raise ValueError("Supply one spectrum for a central point source")
    if ionization == "fixed":
        solve = cloud_transport
        allowed = ("hot_fractions", "cold_fractions")
    elif ionization == "hydrogen":
        solve = hydrogen_transport
        allowed = ("order", "rtol", "maxiter", "dark_start", "cold_recombination")
    else:
        raise ValueError("Choose ionization='fixed' or 'hydrogen'")
    for name in options:
        if name not in allowed:
            raise TypeError(f"Unsupported option {name!r} for axial {ionization} transport")

    column = _column(run, frame)
    light = solve(column, units, bins, stars, rays=0, distributed=False,
                  cooling=None, mixing=None, **options)
    result = dict(energy=light["energy"], covering=light["covering"],
                  emitted_per_sr=light["emitted"][0]/(4*np.pi),
                  transmitted_per_sr=light["escaped"][0]/(4*np.pi))
    if ionization == "hydrogen":
        for name in ("iterations", "opacity_change", "ion_balance"):
            result[name] = light[name]
    return result


def hydrogen_floor(run, units, bins, stars, *, frame=-1, poisson=True, cold_recombination=None):
    """Lower bound on mean photon transmission in the supplied bands.

    Use the same inputs as axis_transmission(..., ionization="hydrogen").
    In stationary hydrogen balance, neither phase can absorb more photons
    than it could recombine if fully ionized. Independently, even opaque
    clouds leave some rays clear. See docs/radiation-axis.md for the proof.
    Set poisson=False to allow correlated cloud positions at fixed volume
    and projected area per cell. Use small clouds and statistically
    representative central rays in either case.
    """
    column = _column(run, frame)
    w = _snapshot(column, units, bins, stars, 0, None, None, False)
    if w.stars.ndim != 1 or not 0. < w.stars.sum() < np.inf:
        raise ValueError("Need a central point source with a positive finite photon rate")

    impact, alpha = (v[:, 0] for v in rates(w.hot_temperature))
    cold_alpha = rates(w.cold_temperature)[1][0, 0] if cold_recombination is None else cold_recombination
    if not 0. < cold_alpha < np.inf:
        raise ValueError("Need a positive finite cold recombination coefficient")

    # Capacities in units of the emitted photons per steradian per second.
    weight = w.volume/w.stars.sum()  # The common 4 pi cancels.
    hot = weight * alpha * w.hot_nH**2
    cold = weight * cold_alpha * w.cold_nH**2 * w.filling.sum(axis=0)

    # Photoionization can only reduce the diffuse H I fraction from its
    # collisional equilibrium value alpha/(alpha + impact).
    # H I cross section decreases above threshold. Use the bin edges to
    # cover even unresolved lines near the threshold.
    edges = np.asarray(bins, float)
    lit = (w.stars > 0.) & (edges[1:] > THRESHOLD[0])
    if not np.any(lit):
        return 1.
    first = max(THRESHOLD[0], edges[:-1][lit].min())
    sigma = cross_sections(first)[0, 0]
    dr = np.diff(w.edges)
    gas_depth = dr * w.hot_nH * sigma * alpha/(alpha + impact)
    # Bound absorption per cloud by its projected area and independently
    # by the sum of the cross sections of all its hydrogen atoms.
    area = np.minimum(w.area, w.cold_nH * sigma)
    cloud_depth = dr * np.sum(area * w.filling, axis=0)

    beam = 1.
    for g, d, rh, rc in zip(np.exp(-gas_depth), cloud_depth, hot, cold):
        # Correlated clouds could block rays missed by all earlier clouds.
        clear = beam*np.exp(-d) if poisson else max(0., beam - d)
        beam = max(clear*g, beam*g - rc, clear - rh, beam - rh - rc)
    return float(beam)
