"""Spherical grain optics sampled at the actual photon group energies."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.special import spherical_jn, spherical_yn

from ..radiation.atoms import EV

_HC = 6.62607015e-27 * 2.99792458e10  # erg cm
DENSITY = (2.2, 3.8)  # graphite and MgFeSiO4, g/cm³ (Draine 2003)

# Original least-squares fits to Draine (2003) using the transform in _index.
# Each triple gives energy (eV), asinh((n-1)*(1+(E/20)^2)), and log(k).
# The two low-energy graphite fits exclude the terms in _graphite.
_PARALLEL = (
    (0.0001, 1.008, -11.737), (0.201, 1.008, -4.129), (0.224, 1.004, -4.061),
    (0.558, 1.007, -3.691), (1.01, 1.024, -3.039), (1.8, 1.086, -1.958),
    (2.91, 1.137, -0.66), (4.1, 0.893, -0.167), (4.99, 0.525, -0.423),
    (6.1, 0.609, -1.268), (8.32, 0.941, -1.667), (9.83, 1.308, -0.957),
    (11.2, 1.599, 0.485), (11.7, 0.895, 0.658), (13.2, 0.033, 0.352),
    (14.1, -0.092, 0.047), (16, 0.006, 0.015), (18.4, -0.628, -0.335),
    (21, -0.353, -0.634), (27.4, -0.738, -1.038), (44, -0.767, -2.524),
)
_PERPENDICULAR = (
    (0.0001, 3.908, -5.435), (0.00419, 3.922, -1.539), (0.00741, 3.994, -0.451),
    (0.0134, 4.15, 2.136), (0.0206, 3.918, 2.865), (0.0308, 3.29, 2.824),
    (0.0475, 2.761, 2.399), (0.0843, 2.543, 1.902), (0.373, 1.998, 1.106),
    (1.97, 1.352, 0.477), (3.02, 1.285, 0.43), (4, 1.227, 0.649),
    (4.46, 0.987, 0.896), (5.21, -0.07, 0.744), (5.75, -0.345, 0.404),
    (6.65, -0.31, -0.257), (8.39, 0.331, -1.386), (9.51, 0.715, -1.489),
    (11.4, 1.215, -0.53), (12.1, 1.293, 0.144), (13.6, 0.746, 0.439),
    (17.1, -0.516, 0.172), (22.9, -0.986, -0.655), (29.2, -0.876, -1.845),
    (35, -0.609, -2.277), (36.1, -0.664, -1.936), (44, -0.767, -2.524),
)
_CARBON = (
    (44, -0.767, -2.524), (92.2, -0.746, -4.831), (180.96, -0.674, -7.026),
    (236.98, -0.56, -7.947), (266.86, -0.363, -8.355), (277, -0.119, -8.484),
    (280, 0.052, -8.538), (282.7, 0.363, -8.483), (283.6, 0.684, -8.038),
    (284, 0.979, -7.43), (284.38, 1.18, -5.545), (284.7, 1.226, -5.037),
    (285.3, 0.556, -4.474), (285.75, -0.572, -4.634), (286.1, -0.653, -5.147),
    (286.6, -0.433, -5.43), (289.5, -0.265, -5.815), (291, 0.081, -5.986),
    (291.6, 0.178, -5.338), (292.4, -0.151, -5.338), (294, -0.384, -5.289),
    (299, -0.512, -5.712), (305, -0.391, -5.545), (310, -0.689, -5.442),
    (315, -0.758, -5.831), (461.61, -0.975, -7.12), (821.46, -1.011, -9.193),
    (2425.7, -0.973, -13.393), (10000, -0.959, -19.19),
)
_SILICATE = (
    (0.0001, 1.622, -4.421), (0.00232, 1.611, -2.499), (0.00912, 1.611, -0.981),
    (0.0214, 1.513, -0.161), (0.039, 1.235, 0.119), (0.0578, 0.901, 0.121),
    (0.0686, 0.623, -0.1), (0.0798, 0.662, -0.638), (0.0881, 0.865, -0.774),
    (0.0991, 0.949, -0.224), (0.115, 0.629, 0.08), (0.134, 0.09, -0.273),
    (0.149, 0.1, -1.185), (0.166, 0.325, -2.717), (0.18, 0.455, -2.872),
    (0.254, 0.597, -3.118), (0.667, 0.645, -3.422), (1.88, 0.643, -3.51),
    (3.96, 0.686, -3.531), (5.61, 0.787, -3.597), (6.28, 0.868, -3.019),
    (8.13, 1.094, -0.975), (8.54, 1.048, -0.644), (11.6, 0.864, -0.134),
    (15.6, 0.331, -0.089), (18.2, -0.15, -0.254), (20.2, -0.338, -0.576),
    (49.6, -0.532, -2.375), (53.9, -0.337, -2.339), (55.2, -0.594, -2.351),
    (97.5, -0.737, -3.557), (104, -0.52, -3.549), (105, -0.445, -3.181),
    (105.6, -0.716, -3.055), (108, -0.88, -3.441), (179.34, -1.122, -4.775),
    (264.94, -1.196, -5.949), (413.53, -1.181, -7.404), (502.38, -1.09, -8.065),
    (527, -0.927, -8.218), (531, -0.825, -7.969), (533, -0.756, -7.942),
    (535, -0.604, -7.692), (536, -0.282, -7.224), (537.5, -0.602, -6.12),
    (539, -1.177, -6.712), (543, -0.979, -7.084), (546, -1.094, -6.807),
    (550, -1.086, -7.189), (555, -1.137, -6.948), (570, -1.197, -7.405),
    (698, -1.116, -8.053), (705, -0.831, -8.108), (706.5, -0.334, -7.337),
    (707.5, -0.721, -6.495), (708.2, -1.276, -6.578), (709.4, -1.383, -7.186),
    (713, -1.256, -7.804), (719, -1.036, -7.703), (720.5, -1.189, -7.286),
    (727, -1.206, -7.675), (946.62, -1.341, -8.366), (1307, -1.34, -9.498),
    (1309, -1.205, -9.274), (1310.5, -1.29, -8.738), (1313, -1.373, -9.166),
    (1318, -1.338, -9.138), (1330, -1.389, -9.288), (1843, -1.362, -10.481),
    (1845.6, -1.314, -9.682), (1849, -1.383, -10.111), (1856, -1.401, -10.166),
    (3945.7, -1.435, -12.987), (7113, -1.375, -15.202), (7116, -1.316, -14.218),
    (7120, -1.325, -13.609), (7130, -1.383, -13.917), (10000, -1.431, -15.235),
)


class Optics(NamedTuple):
    """Radii (cm) and mass opacities (cm²/g of solid) [radius, material, group]."""

    size: np.ndarray
    absorption: np.ndarray
    scattering: np.ndarray
    transport: np.ndarray  # (1 - mean cosine) times scattering


class CrossSections(NamedTuple):
    """Extensive areas in cm², with photon group on the last axis."""

    absorption: jnp.ndarray
    scattering: jnp.ndarray
    transport: jnp.ndarray


def _index(energy, knots):
    """Reconstruct the fitted complex refractive index at energy in eV."""
    e, u, v = np.asarray(knots).T
    y = np.interp(np.log(energy), np.log(e), u + 1j*v)
    return 1 + np.sinh(y.real)/(1 + (energy/20)**2) + 1j*np.exp(y.imag)


def _graphite(energy, size, parallel):
    """Add free carriers and an IR oscillator to the bound-electron response."""
    # Plasma and resonance energies and bulk damping in eV, surface in eV cm.
    if parallel:
        knots = _PARALLEL
        plasma, bulk, surface = .101, .02196, 2.531e-9
        resonance, strength, width = .107593, .004, .001
    else:
        knots = _PERPENDICULAR
        plasma, bulk, surface = .26884, .00012489, 3.0784e-8
        resonance, strength, width = .19676, .0031, .003
    free = -plasma**2/(energy*(energy + 1j*(bulk + surface/size)))
    r = energy/resonance
    vibration = strength/(1 - r*r - 1j*width*r)
    return np.sqrt(_index(energy, knots)**2 + free + vibration)


def _mie(x, m):
    """Sphere efficiencies Q_abs, Q_sca, (1-g)Q_sca for x=2πa/λ, Im(m)≥0."""
    x, m = float(x), complex(m)
    stop = int(x + 4*x**(1/3) + 2)
    n = np.arange(1, stop+1)

    # Exterior Riccati-Hankel functions ξ_n. Avoid cancellation at small x.
    if x < 1:
        orders = np.arange(stop+1)
        h = x*(spherical_jn(orders, x) + 1j*spherical_yn(orders, x))
    else:
        h0 = complex(np.sin(x), -np.cos(x))
        h = [h0, h0*(1/x - 1j)]
        for j in range(1, stop):
            h.append(((2*j+1)/x)*h[-1] - h[-2])
        h = np.asarray(h)

    # Interior logarithmic derivative D_n = (n+1)/z - ψ_(n+1)/ψ_n.
    # Descend from beyond both turning points to select the regular solution.
    z = m*x
    top = max(stop, abs(z))
    ratio = [0j]
    for j in range(int(top + 7*top**(1/3) + 10), 1, -1):
        ratio.append(1/((2*j+1)/z - ratio[-1]))
    d = (n+1)/z - np.asarray(ratio[-stop:])[::-1]

    def multipole(f):
        return (f*h.real[1:] - h.real[:-1])/(f*h[1:] - h[:-1])

    a, b = multipole(d/m + n/x), multipole(d*m + n/x)
    ext = (2*n+1) @ (a.real + b.real)
    sca = (2*n+1) @ (abs(a)**2 + abs(b)**2)
    # Positive sum of squares avoids cancellation when g is nearly one.
    delta = abs(np.diff(a, append=0))**2 + abs(np.diff(b, append=0))**2
    tr = (n*(n+2)/(n+1)) @ delta + ((2*n+1)/(n*(n+1))) @ abs(a-b)**2
    return (2/x**2)*np.array([max(ext-sca, 0.), sca, tr])


def default_optics(photon, *, size=None, density=DENSITY):
    """Build graphite and silicate sphere opacities at group energies in erg.

    Supply increasing radii in cm and solid densities in g/cm³. The default
    grid spans 0.0003–1 μm. Setup uses Mie theory with a compact fit to
    Draine's 2003 dielectric functions. See docs/dust-optics.md for limits.
    """
    energy = np.atleast_1d(np.asarray(photon, float))/EV
    if size is None:
        size = np.geomspace(3.e-8, 1.e-4, 81)
    size = np.atleast_1d(np.asarray(size, float))
    density = np.asarray(density, float)
    if (energy.ndim != 1 or not energy.size or not np.all((energy >= 1.e-4) & (energy <= 1.e4))
            or size.ndim != 1 or not size.size or np.any(np.diff(size) <= 0.)
            or not np.all((size >= 1.e-8) & (size <= 1.e-3))
            or density.shape != (2,) or not np.all(np.isfinite(density) & (density > 0.))):
        raise ValueError("Need 0.0001–10,000 eV photons, 0.0001–10 μm radii and two positive densities")

    q = np.empty((3, len(size), 2, len(energy)))
    for g, e in enumerate(energy):
        x = size*(2*np.pi*e*EV/_HC)

        def efficiencies(m):
            return np.stack([_mie(y, n) for y, n in zip(x, np.broadcast_to(m, x.shape))], axis=1)

        if e < 44:
            parallel = efficiencies(_graphite(e, size, True))
            perpendicular = efficiencies(_graphite(e, size, False))
            q[:, :, 0, g] = (parallel + 2*perpendicular)/3
        else:
            q[:, :, 0, g] = efficiencies(_index(e, _CARBON))
        q[:, :, 1, g] = efficiencies(_index(e, _SILICATE))
    area = .75/(size[:, None, None]*density[None, :, None])
    return Optics(size, *(q*area))


def _sample(table, species, a, mass, groups=None, xp=jnp):
    """Sample mass opacity in log radius, both at setup and during evolution."""
    grid = xp.asarray(table.size)
    k = xp.asarray(species)
    if grid.size > 1:
        hi = xp.clip(xp.searchsorted(grid, a), 1, grid.size-1)
        lo = hi-1
        x = xp.log(xp.clip(a, grid[0], grid[-1])/grid[lo])
        t = (x/xp.log(grid[hi]/grid[lo]))[..., None]

    def at(values):
        v = xp.asarray(values)
        if groups is not None:
            v = v[..., groups]
        if grid.size == 1:
            return v[0, k]
        return (1-t)*v[lo, k] + t*v[hi, k]

    mass = xp.where(a > 0., mass, 0.)[..., None]
    scatter = mass*xp.minimum(a/grid[0], 1.)[..., None]**3
    return CrossSections(mass*at(table.absorption), scatter*at(table.scattering),
                         scatter*at(table.transport))


def cohort_opacities(model, grains, groups=None):
    """Return areas [..., cohort, group] at the current grain radii and masses.

    Optionally select a vector of photon group indices. By default,
    interpolate mass opacity linearly in log radius. The area model
    integrates a positive fit over all radii in each bin.
    """
    from .sizes import surface

    if model.area_optics is not None:
        from .area_optics import opacities
        return opacities(model, grains, groups, cohort=True)
    a, _ = surface(model, grains)
    return _sample(model.optics, model.material, a, grains.mass, groups)


def opacities(model, grains):
    """Return areas [..., group] summed over all cohorts."""
    if model.area_optics is not None:
        from .area_optics import opacities as areas
        return areas(model, grains)
    return CrossSections(*(v.sum(axis=-2) for v in cohort_opacities(model, grains)))
