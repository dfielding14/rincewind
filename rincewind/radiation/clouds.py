"""Continuum absorption in a frozen spherical wind with dilute cool clouds."""

from typing import NamedTuple
import warnings

import numpy as np

from ..observables import cloud_pressure
from .atoms import EV, THRESHOLD, cross_sections, equilibrium
from .ionization import absorber_density, volumes
from .profiles import shell_source
from .remap import source_weights
from .spectra import centers, free_free
from .transfer import _weights, transport


def sphere_shielding(tau):
    """Mean internal / incident flux in a homogeneous sphere of diameter depth tau.

    The chord length divided by the diameter has probability density 2x on
    [0, 1]. Divide the mean absorbed fraction by the mean chord depth 2*tau/3.
    The same factor converts a smeared-out cloud opacity to a Poisson opacity.
    """
    t = np.asarray(tau, float)
    if not np.all(np.isfinite(t) & (t >= 0.)):
        raise ValueError("Optical depths must be nonnegative and finite")
    return sphere_weights(t)[0]


def sphere_weights(tau, xp=np):
    """Escape probability and mean path to absorption or escape in diameters.

    For uniform isotropic emission the first weight also equals the mean
    exposure to outside light. The second tends to 3/8 in a clear sphere.
    """
    small = xp.minimum(tau, .1)
    length = -1/1330560
    for a in (1/134400, -1/15120, 1/1920, -1/280, 1/48, -1/10, 3/8):
        length = a + small*length
    x = xp.maximum(tau, .1)
    escape = 1.5*(1 + 2*(xp.expm1(-x)/x + xp.exp(-x))/x)/x
    return (xp.where(tau < .1, 1-small*length, escape),
            xp.where(tau < .1, length, (1-escape)/x))


def _clouds(data, frame, volume, rho):
    """Cloud radii and filling fractions [class, shell] in code units."""
    if "cold_classes" in data:
        clouds = np.asarray(data["cold_classes"][frame], float)
    elif "cold_U" in data:
        clouds = np.asarray(data["cold_U"][frame], float)[None]
    else:
        raise ValueError("Need a coupled wind archive with cold_U or cold_classes")
    if clouds.ndim != 3 or not len(clouds) or clouds.shape[1:] != (len(volume), 5):
        raise ValueError("Expected five cold integrals per class and shell")
    mass, count = clouds[..., 0], clouds[..., 4]
    if (not np.isfinite(clouds).all() or np.any(mass < 0) or np.any(count < 0)
            or np.any((count > 0) != (mass > 0))):
        raise ValueError("Cloud mass and count must both be positive or both be zero")
    individual = np.divide(mass, count, out=np.zeros_like(mass), where=count > 0)
    radius = np.cbrt(3*individual/(4*np.pi*rho))
    filling = mass/(volume*rho)
    peak = filling.sum(axis=0).max()
    if peak >= 1:
        raise ValueError("Clouds occupy the entire volume of at least one shell")
    if peak >= .1:
        warnings.warn(f"Cloud volume fraction reaches {peak:.3g}. Check the dilute approximation.",
                      RuntimeWarning, stacklevel=3)
    return radius, filling


def _sources(data, frame, units, bins, temperature, cooling, mixing):
    """Use the archived diffuse and mixing energy losses independently."""
    empty = np.zeros((len(temperature), len(bins)-1))
    if cooling is None and mixing is None:
        return empty, empty
    if frame == 0:
        raise ValueError("Cooling requires a preceding interval. "
                         "Use cooling=None and mixing=None for stars alone.")
    dt = (data["t"][frame] - data["t"][frame-1])*units.time
    prev = np.asarray(data["q"][frame-1])
    if (not 0 < dt < np.inf or not np.isfinite(prev).all()
            or prev.shape != (len(temperature), 4) or np.any(prev[:, [0, 2]] <= 0)):
        raise ValueError("Need a positive output interval with physical gas in each shell")
    hot = .5*(temperature + units.temperature*prev[:, 2]/prev[:, 0])
    mixed = np.sqrt(hot*units.temperature*data["cloud_temperature"])

    def emit(key, temp, spectrum):
        if spectrum is None:
            return empty
        if key not in data:
            raise ValueError(f"The spectrum requires cumulative {key} per shell")
        losses = np.asarray(data[key])
        power = (losses[frame] - losses[frame-1])*units.energy/dt
        if power.shape != hot.shape or not np.all(np.isfinite(power) & (power >= 0)):
            raise ValueError(f"Expected nondecreasing {key} per shell")
        return shell_source(bins, temp, power, spectrum)

    return emit("shell_radiated", hot, cooling), emit("mix_shell_radiated", mixed, mixing)


class _Wind(NamedTuple):
    """Geometry, gas conditions and sources for one two-phase snapshot."""

    edges: np.ndarray
    volume: np.ndarray
    radius: np.ndarray
    filling: np.ndarray
    area: np.ndarray  # Projected area per occupied volume (cm^-1).
    hot_nH: np.ndarray
    cold_nH: np.ndarray
    hot_temperature: np.ndarray
    cold_temperature: float
    energy: np.ndarray
    stars: np.ndarray
    shells: np.ndarray
    layers: np.ndarray | None


def _snapshot(data, units, bins, stars, frame, cooling, mixing, distributed):
    if "geometry_kind" in data:
        raise ValueError("Cloud transport requires a spherical archive without a tube geometry")
    if "cloud_temperature" not in data:
        raise ValueError("Need a wind archive with a cloud temperature")
    frame = range(len(data["t"]))[frame]
    x = np.asarray(data["edges"][frame], float)
    q = np.asarray(data["q"][frame], float)
    tc = float(data["cloud_temperature"])
    if (x.ndim != 1 or x.size < 2 or x[0] < 0 or not np.all(np.diff(x) > 0)
            or not np.isfinite(x).all() or q.shape != (x.size-1, 4)
            or not np.isfinite(q).all() or np.any(q[:, [0, 2]] <= 0) or not 0 < tc < np.inf):
        raise ValueError("Invalid shell geometry, gas state or cloud temperature")

    energy = centers(bins)
    th = units.temperature*q[:, 2]/q[:, 0]
    rho_c = cloud_pressure(data, frame, q[:, 2])/tc
    radius, filling = _clouds(data, frame, volumes(x), rho_c)
    radius = radius*units.length
    edges = x*units.length
    area = np.divide(.75, radius, out=np.zeros_like(radius), where=radius > 0)
    shells, layers = _sources(data, frame, units, bins, th, cooling, mixing)
    stars = np.asarray(stars, float)
    if stars.shape not in (energy.shape, shells.shape) or not np.all(np.isfinite(stars) & (stars >= 0)):
        raise ValueError("Expected nonnegative finite stellar rates per group or per shell and group")
    if distributed:
        if stars.shape != energy.shape:
            raise ValueError("distributed=True requires a single stellar spectrum")
        stars = source_weights(x, data["rsrc"])[:, None]*stars
    return _Wind(edges, volumes(edges), radius, filling, area, units.nH*q[:, 0],
                 units.nH*rho_c, th, units.temperature*tc, energy, stars, shells,
                 None if mixing is None else layers)


def _field(w, opacity, rays, blocked=0.):
    """Transport each source separately. Some mixing photons may be absorbed at birth."""
    path, escaped = transport(w.edges, opacity, w.stars, w.shells, rays=rays)
    stars = w.stars if w.stars.ndim == 1 else w.stars.sum(0)
    emitted = np.stack((stars, w.shells.sum(0)))
    if w.layers is not None:
        field = transport(w.edges, opacity, np.zeros_like(w.energy), w.layers-blocked, rays=rays)
        path = np.concatenate((path, field.path[1:]))
        escaped = np.vstack((escaped, field.escaped[1]))
        emitted = np.vstack((emitted, w.layers.sum(0)))
    hits = w.area*np.diff(w.edges)*w.filling
    result = dict(edges=w.edges, energy=w.energy, cloud_radius=w.radius, cloud_filling=w.filling,
                  hot_nH=w.hot_nH, cold_nH=w.cold_nH,
                  hot_temperature=w.hot_temperature, cold_temperature=w.cold_temperature,
                  cloud_hits=hits, covering=-np.expm1(-hits.sum()),
                  emitted=emitted, escaped=escaped, flux=path/w.volume[:, None])
    return result, path


def cloud_transport(data, units, bins, stars, *, frame=-1, hot_fractions=None,
                    cold_fractions=None, cooling=free_free, mixing=None, surface=False,
                    distributed=False, rays=2):
    """Transfer starlight and diffuse gas cooling through one coupled wind frame.

    Pass radiation.Units, energy bin edges (eV), and stellar photon rates
    per group (s^-1). Set distributed=True to spread the stars uniformly
    over the wind source. Ion fractions are held fixed. Defaults are
    collisional equilibrium at each phase's temperature. Supply a vector
    [H I, H II, He I, He II, He III] per shell or per shell and cloud class
    to specify another state.

    The default cooling spectrum uses the preceding interval's diffuse
    losses only. Set cooling=None for stars alone. Pass a spectral function
    like free_free to mixing to enable a third source from mix_shell_radiated.
    With surface=True these photons start on their parent cloud (one size
    class only). See transport for the angular quadrature.

    Returns instantaneous rates. Radiation arrays separate stars, diffuse
    and optional mixing light. Cold arrays retain a class axis even for one
    size. See docs/radiation-clouds.md for units, shapes and assumptions.
    """
    w = _snapshot(data, units, bins, stars, frame, cooling, mixing, distributed)
    if surface and (mixing is None or len(w.radius) != 1):
        raise ValueError("Surface emission requires a mixing spectrum and one cloud class")
    if hot_fractions is None:
        hot_fractions = equilibrium(w.hot_temperature)
    if cold_fractions is None:
        cold_fractions = equilibrium(w.cold_temperature)
    hot = absorber_density(w.hot_nH, np.broadcast_to(hot_fractions, (len(w.volume), 5)),
                           units.helium)
    cold = absorber_density(w.cold_nH, np.broadcast_to(cold_fractions, (*w.radius.shape, 5)),
                            units.helium)
    sigma = cross_sections(w.energy)
    hot_opacity = hot @ sigma
    internal = cold @ sigma
    diameter_tau = 2*w.radius[..., None]*internal
    factor = sphere_shielding(diameter_tau)
    opacity = hot_opacity + (internal*factor*w.filling[..., None]).sum(axis=0)

    blocked = 0.
    if surface:
        # Half of isotropically emitted photons head into the parent.
        # Their chord fraction is uniform on [0, 1], giving a mean
        # path (both hemispheres) of R * (1 - (1-exp(-tau))/tau)/tau.
        local = w.layers*w.radius[0, :, None]*_weights(diameter_tau[0])[1]
        blocked = local*internal[0]
    result, path = _field(w, opacity, rays, blocked)
    cloud_path = path[:, None]*factor*w.filling[..., None]
    if surface:
        cloud_path[2, 0] += local
        result["parent_absorbed"] = blocked
        result["without_parent"] = w.layers[w.radius[0] == 0].sum(axis=0)
    result["hot_absorbed"] = path*hot_opacity
    result["cold_absorbed"] = cloud_path*internal
    # Each absorption creates one ion and a primary photoelectron. Inside
    # a cloud the flux is attenuated and only its occupied volume contributes.
    excess = sigma*np.maximum(w.energy - THRESHOLD[:, None], 0.)*EV
    for name, travel, density, occupied in (("hot", path, hot, w.volume),
                                            ("cold", cloud_path, cold, w.volume*w.filling)):
        weighted = travel @ sigma.T
        occupied = occupied[..., None]
        result[name+"_photo_rate"] = np.divide(weighted, occupied, out=np.zeros_like(weighted),
                                                where=occupied > 0)
        result[name+"_photoionized"] = weighted*density
        result[name+"_heat"] = ((travel @ excess.T)*density).sum(axis=-1)
    return result
