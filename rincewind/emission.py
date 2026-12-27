"""Intrinsic powers and spherical projections of optically thin emission."""

from dataclasses import fields

import jax.numpy as jnp
import numpy as np
from scipy.special import erf, ndtr, roots_legendre

from . import cascade, cloud_sources
from .clouds import Clouds, TEMPERATURE_RTOL, rates
from .feedback import Wake
from .observables import KPC, Units, bin_edges, snapshot
from .physics import GAMMA, Cooling

COMPONENTS = ("mix", "hot", "cold")
ARCSEC_PER_RADIAN = 180*3600/np.pi


def _parameter(value, shape, name, upper=np.inf):
    a = np.broadcast_to(np.asarray(value, float), shape)
    if np.any(~np.isfinite(a) | (a < 0) | (a > upper)):
        raise ValueError(f"{name} must be finite and between 0 and {upper}")
    return a


def _stirring(run, frame, mass):
    """Specific hot eddy energy and the solver's local exchange fields."""
    params = {f.name: float(run["wake_"+f.name]) for f in fields(Wake)
              if "wake_"+f.name in run}
    wake = Wake(**params) if params else None

    def inventory(prefix):
        K = np.asarray(run[prefix+"turbulent_energy"][frame], float)
        length = np.asarray(run[prefix+"turbulent_length"][frame], float)
        if any(a.shape != mass.shape or not np.all(np.isfinite(a) & (a >= 0.))
               for a in (K, length)):
            raise ValueError("Expected nonnegative turbulent energy and length per shell")
        return cascade.inject(K, length)

    KL = None
    if "stellar_turbulent_energy" in run or "wake_turbulent_energy" in run:
        KL = jnp.column_stack((inventory("stellar_"), inventory("wake_")))
    elif "turbulent_energy" in run:
        KL = inventory("")
    k = 0. if KL is None else np.asarray(cascade.energy(KL))/mass
    return k, cloud_sources._fields(None, mass, KL, wake)


def _class_powers(run, frame, s, units, model, mix_fraction, hot_fraction, cold_emissivity):
    """Powers per (class, component, cell). Store the hot power just once."""
    if not isinstance(units, Units):
        raise TypeError("units must be a rincewind.observables.Units instance")
    mix = _parameter(mix_fraction, s.vc.shape, "mix_fraction", 1.)
    hot = _parameter(hot_fraction, (len(s.q),), "hot_fraction", 1.)
    cold = _parameter(cold_emissivity, s.vc.shape, "cold_emissivity")
    rho, vh, p, _ = s.q.T
    Th, Tc = p/rho, s.cloud_temperature
    L = np.zeros((len(s.vc), 3, len(rho)))
    if np.any(mix) or np.any(hot):
        table = np.asarray(run["cooling"])
        cooling = Cooling(*table.T) if len(table) else None
        if np.any(mix):
            if model is None:
                model = Clouds.from_run(run)
            if model.temperature != Tc:
                raise ValueError("model.temperature must match cloud_temperature")
            C = s.cold_U if "cold_classes" in run else s.cold_U[0]
            surface = run["cloud_surface"][frame] if "cloud_surface" in run else None
            if surface is None and model.stretching:
                raise ValueError("Mixing power with stretching requires cloud_surface")
            if model.retained_mass and "cloud_retained_mass" not in run:
                raise ValueError("This mixing law requires cloud_retained_mass")
            retained = run["cloud_retained_mass"][frame] if model.retained_mass else None
            k, stirring = _stirring(run, frame, rho*s.volume)
            r = rates(jnp.asarray(s.q), jnp.asarray(C), model, cooling,
                      volume=jnp.asarray(s.volume), position=jnp.asarray(s.position),
                      time=jnp.asarray(s.time), confining=s.cloud_pressure,
                      surface=surface, retained_mass=retained, fields=stirring)
            # Instantaneous limit of the energy loss in multiphase.exchange.
            specific = GAMMA/(GAMMA-1)*(Th-Tc) + .5*(vh-s.vc)**2 + k
            L[:, 0] = mix*(np.asarray(r.grow)*specific+np.asarray(r.partial))*units.luminosity_erg_s
        if np.any(hot) and cooling is not None:
            active = Th > cooling.cutoff*(1+TEMPERATURE_RTOL)
            L[0, 1] = hot*s.volume*rho**2*np.where(active, cooling(Th), 0.)*units.luminosity_erg_s
    # The shell-averaged density is diluted. Use the occupied volume M/rho_cl.
    cloud_volume = s.cold_U[..., 0]*Tc/s.cloud_pressure
    L[:, 2] = cold*cloud_volume*units.length_cm**3
    if not np.isfinite(L).all() or np.any(L < 0.):
        raise ValueError("Nonfinite or negative shell luminosity")
    return L


def shell_luminosity(run, *, units, frame=-1, mix_fraction=1., hot_fraction=0.,
                     cold_emissivity=0., model=None):
    """Intrinsic erg/s per (component, cell) for a sphere or tube.

    Rows give mixing, diffuse hot and cold power, with all cloud classes
    included. See emission for parameter definitions. No projection is made.
    """
    s = snapshot(run, frame, cloud_class="all")
    return _class_powers(run, frame, s, units, model, mix_fraction, hot_fraction,
                         cold_emissivity).sum(axis=0)


def _cube_difference(a, b):
    return (b-a)*(b*b+b*a+a*a)


def _angular_cdf(a, b, impact, mu):
    """Volume fraction outside a cylinder and with |cos(theta)| <= mu.

    At r > impact the angular fraction is min(mu, sqrt(1-(impact/r)^2)).
    Integrate each branch against 3 r^2 dr, splitting at their intersection.
    """
    lo = np.maximum(a, impact)
    sine = np.sqrt(np.maximum(np.finfo(float).tiny, (1.-mu)*(1.+mu)))
    r = np.clip(impact/sine, lo, b)
    z0 = np.sqrt((lo-impact)*(lo+impact))
    z = np.sqrt((r-impact)*(r+impact))
    # Rationalize z-z0 for thin shells.
    dz = (r-lo)*(r+lo)/np.where(z > 0, z+z0, 1.)
    return (dz*(z*z+z*z0+z0*z0) + mu*_cube_difference(r, b))/_cube_difference(a, b)


def _normal_tail(x):
    """Gaussian smoothing correction to the positive part max(x, 0)."""
    x = np.minimum(abs(x), 40.)
    return np.exp(-.5*x*x)/np.sqrt(2*np.pi) - x*ndtr(-x)


# The tapered part of the angular CDF can bend sharply near its upper end.
# Cluster quadrature nodes there with a square change of variable on [0, 1].
_x, _w = roots_legendre(64)
_x = (_x+1)/2
_w = _w*_x/np.sqrt(2*np.pi)
_x = _x**2


def _blurred_cdf(a, b, impact, fraction, v, u, sigma):
    """Convolve the signed angular CDF with a normal velocity distribution."""
    if u < 1.e-6*sigma:
        return fraction*erf(v/(np.sqrt(2)*sigma))
    # The CDF is a linear ramp to m0, a curved shoulder, then constant from m1.
    m0 = np.sqrt(np.maximum(0., (a-impact)*(a+impact)))/a if a else (impact == 0).astype(float)
    m1 = np.sqrt((b-impact)*(b+impact))/b
    f = np.minimum(v/u, m0) + sigma/u*(
        _normal_tail((v+u*m0)/sigma) - _normal_tail((v-u*m0)/sigma))
    f += (fraction-m0)*(ndtr((v-u*m1)/sigma) - ndtr((-v-u*m1)/sigma))
    # Integrate only the shoulder where it overlaps the Gaussian.
    for sign in (1., -1.):
        low = np.maximum((u*m0-sign*v)/sigma, -9.)
        high = np.minimum((u*m1-sign*v)/sigma, 9.)
        row, col = np.nonzero(low < high)
        for start in range(0, len(row), 2048):
            i, j = row[start:start+2048], col[start:start+2048]
            width = high[i, j]-low[i, j]
            z = high[i, j, None]-width[:, None]*_x
            mu = np.clip((sign*v[j, None]+sigma*z)/u, 0., 1.)
            shoulder = _angular_cdf(a, b, impact[i], mu)-m0[i]
            f[i, j] += sign*width*np.sum(_w*np.exp(-.5*z*z)*shoulder, axis=1)
    return f


def _project(edges, impact, velocity, power, speed, sigma):
    """Project each component using uniform shell emissivity on both hemispheres."""
    image = np.zeros((3, len(impact)-1, len(velocity)-1))
    aperture = np.zeros((3, len(impact)-1))
    outside_aperture, outside_velocity = np.zeros((2, 3))
    v, index = np.unique(abs(velocity), return_inverse=True)
    total = power.sum(axis=0)
    for k in np.flatnonzero(np.any(total > 0., axis=0)):
        a, b = edges[k:k+2]
        n = min(len(impact)-1, np.searchsorted(impact, b))
        if not n:
            outside_aperture += total[:, k]
            continue
        p = np.minimum(impact[:n+1, None], b)
        fraction = _angular_cdf(a, b, p, 1.)
        ring = np.maximum(-np.diff(fraction, axis=0), 0.)
        aperture[:, :n] += total[:, k, None]*ring.T
        outside_aperture += total[:, k]*max(0., 1.-fraction[0, 0]+fraction[-1, 0])
        for c, h in zip(*np.nonzero(power[:, :, k])):
            u, width = abs(speed[c, h, k]), sigma[h, k]
            if width:
                f = _blurred_cdf(a, b, p, fraction, v, u, width)
            elif u:
                f = _angular_cdf(a, b, p, np.minimum(v/u, 1.))
            else:
                f = fraction*(v > 0.)
            # Difference nested cylinders. Enforce CDF bounds at roundoff.
            cdf = np.clip(-np.diff(f, axis=0), 0., ring)
            cdf = np.maximum.accumulate(cdf, axis=1)
            signed = .5*cdf[:, index]*np.sign(velocity)
            image[h, :n] += power[c, h, k]*np.diff(signed, axis=1)
            missed = ring[:, 0]-(signed[:, -1]-signed[:, 0])
            outside_velocity[h] += power[c, h, k]*np.maximum(missed, 0.).sum()
    return image, aperture, outside_aperture, outside_velocity


def emission(run, impact_edges, velocity_edges, *, units, frame=-1, mix_fraction=1.,
             hot_fraction=0., cold_emissivity=0., mix_velocity=0., sigma_kms=0.,
             redshift=0., model=None):
    """Synthesize an optically thin position–velocity diagram of a spherical run.

    Specify physical bin edges in kpc and km/s and the simulation scales with
    Units. Fractions select a share of the instantaneous mixing and diffuse
    cooling luminosities. The default maps the entire mixing power. Cold
    emissivity is an extra power per occupied cloud volume in erg/s/cm³.
    mix_velocity weights the hot speed in the mixing layer (0 for cold).
    Each accepts one value or one per shell. The mixing and cold parameters
    can also vary by (class, shell). Mixing power includes any interface
    stretching, stirring and specific eddy energy lost to condensation.
    Line widths remain explicit. sigma_kms is a Gaussian standard deviation,
    broadcastable to (3, n) in component order (mix, hot, cold).
    For user callbacks pass the original Clouds object as model.

    Returns luminosity [erg/s per bin] and surface_brightness
    [erg/s/cm²/arcsec² per km/s] on (annulus, velocity). The spectrum
    [erg/s per km/s] covers the selected annuli. The radial profile
    [erg/s/cm²/arcsec²] includes all velocities. Redshift dims both brightness
    outputs. See docs/emission.md for component powers and aperture losses.
    """
    impact = bin_edges(impact_edges, "impact_edges")
    v = bin_edges(velocity_edges, "velocity_edges")
    if impact[0] < 0:
        raise ValueError("impact_edges must be nonnegative")
    if np.ndim(redshift) or not 0 <= redshift < np.inf:
        raise ValueError("redshift must be a finite, nonnegative scalar")
    s = snapshot(run, frame, cloud_class="all")
    if s.geometry is not None:
        raise ValueError("A tube area does not define a sky projection. Use shell_luminosity for intrinsic power")
    n = len(s.q)
    w = _parameter(mix_velocity, s.vc.shape, "mix_velocity", 1.)
    sigma = _parameter(sigma_kms, (3, n), "sigma_kms")
    L = _class_powers(run, frame, s, units, model, mix_fraction, hot_fraction, cold_emissivity)
    vh = np.broadcast_to(s.q[:, 1], s.vc.shape)
    speed = units.velocity_kms*np.stack([(1.-w)*s.vc+w*vh, vh, s.vc], axis=1)
    components, aperture, outside_aperture, outside_velocity = _project(
        s.x, impact/units.length_kpc, v, L, speed, sigma)
    image = components.sum(axis=0)
    area = np.pi*KPC**2*np.diff(impact)*(impact[1:]+impact[:-1])
    factor = 4*np.pi*area*ARCSEC_PER_RADIAN**2*(1.+redshift)**4
    dv = np.diff(v)
    return dict(impact_edges=impact, velocity_edges=v, components=np.array(COMPONENTS),
                luminosity=image, component_luminosity=components, shell_luminosity=L.sum(axis=0),
                surface_brightness=image/factor[:, None]/dv,
                spectrum=image.sum(axis=0)/dv, profile=aperture.sum(axis=0)/factor,
                outside_aperture=outside_aperture, outside_velocity=outside_velocity)
