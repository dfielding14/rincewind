"""Energy exchange between comoving grains and plasma in cgs units."""

from math import log10, pi, sqrt

from jax import lax
import jax.numpy as jnp

from ..radiation.atoms import EV, K_B, M_H
from .model import radius
from .optics import cohort_opacities

M_E = 9.1093837e-28  # g
_SPEED = sqrt(8*K_B/(pi*M_E))  # mean thermal speed of electrons per sqrt(K)


def _electron_deposition(column, T):
    """Fit to Dwek (1987), Eqs. 2–5. Column in g/cm², T in K."""
    logT = jnp.log10(jnp.maximum(T, 1.e3))
    logE = logT + log10(K_B/EV)
    # Grain mass column divided by the electron stopping range at kT.
    x = column * 10.**(8.15 - logE*(.502 + .1466*logE))
    t = jnp.minimum(logT-7., 2.)
    c = .363 + t*(.021*t - .088)
    d = (.313 - .140*t)**2
    e = jnp.maximum(.194 - .295*t, 0.)**4
    z = x*(c + x*(d + x*e))
    return .875*z/(1. + z)


def collisions(model, grains, ne, nH, T, Tdust=0.):
    """Gas power deposited in grains [erg/s] by electrons and H nuclei.

    Densities [cm⁻³] and temperatures [K] broadcast over cells. The hot
    gas limit follows Dwek (1987). The optional common grain temperature
    gives signed thermal exchange proportional to T − Tdust.
    """
    a = radius(model, grains)
    area = grains.number*(pi*a**2)
    T = jnp.asarray(T)
    h_e = _electron_deposition((4./3.)*a*model.density, T[..., None])
    # H deposits min(E, 133 keV × a/μm). Average over Maxwellian impacts.
    x = (133.e3*EV/K_B)*1.e4*a/jnp.maximum(T[..., None], 1.)
    h_H = -jnp.expm1(-x) - .5*x*jnp.exp(-x)
    rate = ne*jnp.sum(area*h_e, axis=-1)
    rate += nH*sqrt(M_E/M_H)*jnp.sum(area*h_H, axis=-1)
    return model.cooling*(2*K_B*_SPEED)*jnp.sqrt(T)*(T - Tdust)*rate


def _attempts(a, material, E):
    """Weingartner & Draine (2001) surface yield and electron energies [eV]."""
    a = jnp.maximum(a[..., None]*1.e8, 1.)  # Å
    carbon = material[:, None] == 0
    W = jnp.where(carbon, 4.4, 8.)
    q = 14.40/a  # e²/a [eV]
    high = jnp.maximum(E - W - (.5 + .6/a)*q, 0.)
    width = high + q
    x = width/W
    bulk = jnp.where(carbon, .009*x**5/(1. + .037*x**5), .5*x/(1. + 5.*x))

    def geometry(x):
        return 1. - 2.*(x + jnp.expm1(-x))/x**2

    # Photon attenuation and electron escape lengths of 100 Å and 10 Å.
    enhancement = geometry(.11*a)/geometry(.01*a)
    return jnp.minimum(1., bulk*enhancement), high, width


def _potential(current, capture, kT, high, width):
    """Nonnegative grain potential energy eU [eV] from balanced currents."""
    def rates(u):
        r = jnp.maximum(high - u, 0.)/width
        emitted = jnp.sum(current*r**2*(3. - 2.*r), axis=-1, keepdims=True)
        return emitted, capture*(1. + u/kT)

    def bisect(_, bounds):
        lo, hi = bounds
        u = .5*(lo + hi)
        emitted, collected = rates(u)
        rises = emitted > collected
        return jnp.where(rises, u, lo), jnp.where(rises, hi, u)

    edge = jnp.max(jnp.where(current > 0., high, 0.), axis=-1, keepdims=True)
    # At a charged root, capture cannot exceed neutral emission.
    limit = kT*(rates(0.)[0]/jnp.where(capture > 0., capture, 1.) - 1.)
    hi = jnp.clip(limit, 0., edge)
    steps = 8 if current.shape[-1] == 1 else 12
    lo, hi = lax.fori_loop(0, steps, bisect, (jnp.zeros_like(hi), hi))

    # Near the upper threshold the escaping current vanishes quadratically.
    def residual(u):
        emitted, collected = rates(u)
        tiny = jnp.finfo(emitted.dtype).tiny
        return jnp.sqrt(jnp.maximum(emitted, tiny)) - jnp.sqrt(jnp.maximum(collected, tiny))

    left, right = residual(lo), residual(hi)
    u = lo + (hi-lo)*left/jnp.where(left > right, left-right, 1.)
    return jnp.where(capture > 0., jnp.clip(u, lo, hi), edge)


def photoelectric(model, grains, absorbed, flux, ne, T):
    """Gas heating [erg/s] from absorbed 6–13.6 eV photons.

    Supply the measured dust absorption [erg/s] and scalar photon flux
    [cm⁻² s⁻¹] per group, electron density [cm⁻³] and gas temperature [K].
    Cohorts share each group's power in proportion to their absorbing areas.
    Only explicitly supplied FUV groups can heat or charge the grains.
    """
    groups = model.fuv
    if not groups.size:
        return jnp.zeros(jnp.broadcast_shapes(jnp.shape(absorbed)[:-1], jnp.shape(flux)[:-1],
                                              grains.mass.shape[:-1], jnp.shape(ne), jnp.shape(T)))
    E = model.photon[groups]/EV
    flux = jnp.asarray(flux)[..., groups]
    cross = cohort_opacities(model, grains, groups).absorption
    a = radius(model, grains)
    attempt, high, width = _attempts(a, model.material, E)
    current = cross*attempt*flux[..., None, :]

    T = jnp.maximum(T, 1.)
    sticking = -.5*jnp.expm1(-a/1.e-7)
    capture = (ne*_SPEED*jnp.sqrt(T))[..., None]*grains.number*(pi*a**2)*sticking
    u = _potential(current, capture[..., None], (K_B/EV)*T[..., None, None], high, width)
    r = jnp.maximum(high-u, 0.)/width
    # First moment of the escaping part of the parabolic energy distribution.
    heat = attempt*(width/E)*r**3*(1. - .5*r)
    total = cross.sum(axis=-2)
    efficiency = (cross*heat).sum(axis=-2)/jnp.where(total > 0., total, 1.)
    power = jnp.where(flux > 0., jnp.asarray(absorbed)[..., groups], 0.)
    return model.pe*jnp.sum(power*efficiency, axis=-1)
