"""Direct starlight along the central near-side ray of a cloudy wind."""

import numpy as np

from ..observables import snapshot
from .clouds import cloud_transport
from .ionization import volumes
from .skins import hydrogen_transport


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

    s = snapshot(run, frame, cloud_class="all")
    # q already contains the tube gas density. Preserve cold mass and count
    # per volume in each class, hence radii, filling fractions and hits per cm.
    # Spherical shells give the point source its inverse-square dilution.
    scale = volumes(s.x) / s.volume
    column = dict(t=[s.time], edges=[s.x], q=[s.q], cloud_temperature=s.cloud_temperature,
                  cold_classes=[s.cold_U * scale[:, None]])
    light = solve(column, units, bins, stars, rays=0, distributed=False,
                  cooling=None, mixing=None, **options)
    result = dict(energy=light["energy"], covering=light["covering"],
                  emitted_per_sr=light["emitted"][0]/(4*np.pi),
                  transmitted_per_sr=light["escaped"][0]/(4*np.pi))
    if ionization == "hydrogen":
        for name in ("iterations", "opacity_change", "ion_balance"):
            result[name] = light[name]
    return result
