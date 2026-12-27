"""Optically thin reradiation by equilibrium grains with a power-law opacity."""

from math import log, pi

import jax.numpy as jnp
from jax import lax
from jax.scipy.special import gammaln, zeta

from ..radiation.atoms import K_B

_C = 2.99792458e10     # cm/s
_H = 6.62607015e-27    # erg s
_NU = _C / 0.05        # Hz at 500 microns
_TREF = _H*_NU / K_B
_FLUX = 8*pi*_H*_NU**4 / _C**2


def _log_integral(s):
    return gammaln(s) + jnp.log(zeta(s, 1.))


def _equilibrium(model, grains, power):
    """Solve P = M κ₅₀₀ F Γ(s) ζ(s) (kT/hν₅₀₀)^s in log space."""
    mass = jnp.sum(grains.mass, axis=-1)
    power = jnp.asarray(power)
    dark = (mass == 0) | (power == 0)
    s = 4. + model.ir_beta
    log_scale = jnp.log(jnp.where(dark, 1., power)) - _log_integral(s)
    log_mass = jnp.log(jnp.where(dark, 1., mass))
    log_ratio = (log_scale - log_mass - jnp.log(model.ir_kappa) - log(_FLUX)) / s
    return dark, log_ratio, log_scale


def temperature(model, grains, power):
    """Equilibrium temperature [K] per cell for net grain heating [erg/s].

    Sum solid mass [g] over the last (cohort) axis. All cohorts in the cell
    share one temperature. Empty and unheated cells return zero.
    """
    dark, log_ratio, _ = _equilibrium(model, grains, power)
    return jnp.where(dark, 0., _TREF * jnp.exp(log_ratio))


def equilibrate(model, grains, radiant, collisional, T):
    """Return signed gas-to-grain heat and escaping IR power [erg/s].

    Supply nonnegative radiant heating after work and photoelectric losses,
    collision power at zero grain temperature, and gas temperature T [K].
    The collision rate coefficient stays fixed as the grains equilibrate.
    """
    radiant, collisional, T = map(jnp.asarray, (radiant, collisional, T))
    total = radiant + collisional
    T0 = temperature(model, grains, total)
    ratio = T0 / jnp.where(T > 0., T, 1.)
    b = (collisional / jnp.where(total > 0., total, 1.)) * ratio
    s = 4. + model.ir_beta

    def refine(_, y):
        # Halley's method for y^s + b y = 1, where y = Tdust/T0.
        u, v = y**s, b*y
        f, d = u + v - 1., s*u + v
        return y - y*f / (d - .5*f*s*(s-1.)*u/d)

    y = lax.fori_loop(0, 4, refine, 1. / jnp.maximum(b, 1.))
    # Avoid subtracting large powers to obtain a small heat flux or IR flux.
    heat = collisional * (1. - ratio*y)
    sqrt_fraction = y**(.5*s)  # y**s alone can underflow in almost empty cells.
    emitted = total*sqrt_fraction*sqrt_fraction
    strong = b*y > .5
    heat = jnp.where(strong, emitted - radiant, heat)
    infrared = jnp.where(strong, emitted, radiant + heat)
    return jnp.where(T0 == 0., 0., heat), jnp.where(T0 == 0., 0., infrared)


def emission(model, grains, power, frequency):
    """Return escaping Lν [erg/s/Hz], with frequency [Hz] on the last axis.

    Supply a vector of nonnegative frequencies and net heating power [erg/s]
    per cell. Its full spectrum integrates to power if grains are present.
    """
    nu = jnp.asarray(frequency)
    if nu.ndim != 1:
        raise ValueError("frequency must be a vector in Hz")
    dark, log_ratio, log_scale = _equilibrium(model, grains, power)
    log_nu = jnp.log(jnp.where(nu == 0, _NU, nu))
    log_x = log_nu - log(_NU) - log_ratio[..., None]  # x = hν/kT
    # x/(exp(x)-1) tends to one at small x and underflows deep in the Wien tail.
    x = jnp.exp(jnp.clip(log_x, -40., 40.))
    log_correction = -x - jnp.log(-jnp.expm1(-x) / x)
    log_lnu = log_scale[..., None] - log_nu + (3. + model.ir_beta)*log_x + log_correction
    return jnp.where(dark[..., None] | (nu == 0), 0., jnp.exp(log_lnu))


def emission_opacity(model, Tdust):
    """Luminosity-weighted absorption opacity [cm²/g dust] for Tdust [K].

    Multiplying by the foreground dust column [g/cm²] bounds the fraction
    of emitted power absorbed along a ray. Return zero for dark grains.
    """
    T = jnp.asarray(Tdust)
    beta = model.ir_beta
    moment = _log_integral(4. + 2.*beta) - _log_integral(4. + beta)
    log_ratio = jnp.log(jnp.where(T == 0., 1., T) / _TREF)
    return jnp.where(T == 0., 0., model.ir_kappa * jnp.exp(moment + beta*log_ratio))
