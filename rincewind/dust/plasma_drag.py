"""Estimate Coulomb slowing from grain charge moments. See docs/grain-collisions.md."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import EV, K_B, M_H
from .encounters import enhancement
from .model import radius
from .thermal import M_E


E2 = 14.40e-8*EV  # elementary charge squared [erg cm]


def _width(a, work, energy):
    """Width of the valence electron energy distribution [eV]."""
    return energy-work + (.5-.6e-8/a)*E2/(EV*a)


def table(model):
    """Photoelectron supply before escape losses [cm²/g] on the optics grid."""
    a, E = model.optics.size[:, None], model.photon/EV
    supply = np.zeros_like(model.optics.absorption)
    for k in np.unique(model.material):
        W = 4.4 if k == 0 else 8.
        b = np.maximum(_width(a, W, E), 0.)
        bulk = .009*b**5/(.037*b**5+W**5) if k == 0 else .5*b/(W+5.*b)
        yield0 = np.minimum(1., bulk*enhancement(a*1.e8, E, silicate=k == 1))
        supply[:, k] = model.optics.absorption[:, k]*yield0
    return supply


def _current(model, supply, a, flux):
    """Photoelectrons per geometric area and photon group [cm⁻² s⁻¹]."""
    grid = jnp.asarray(model.optics.size)
    supply = jnp.asarray(supply)
    k = model.material
    if grid.size == 1:
        opacity = supply[0, k]
    else:
        i = jnp.clip(jnp.searchsorted(grid, a), 1, grid.size-1)
        t = jnp.clip(jnp.log(a/grid[i-1])/jnp.log(grid[i]/grid[i-1]), 0., 1.)[..., None]
        opacity = (1.-t)*supply[i-1, k] + t*supply[i, k]
    return opacity*((4./3.)*model.density*a)[..., None]*flux[..., None, :]


def _moments(tau, ion, light, inverse):
    """Approximate mean charge and variance from current balance and its slope.

    tau is akT/e². Currents are in units of geometric electron capture.
    inverse is e²/a divided by the photoelectron energy width per group.
    """
    zero = 1.+jnp.sqrt(np.pi/(2.*tau))

    def emit(z):
        u = jnp.clip(1.-(z[..., None]+1.)*inverse, 0., 1.)
        return jnp.sum(light*u**2*(3.-2.*u), axis=-1)

    def currents(z):
        # Draine–Sutin collection factors, interpolated between 0 and ±1.
        v = jnp.maximum(1., abs(z))
        attr = (1.+v/tau)*(1.+jnp.sqrt(2./(tau+2.*v)))
        rep = (1.+1./jnp.sqrt(4.*tau+3.*v))**2*jnp.exp(-v/(tau*(1.+1./jnp.sqrt(v))))
        f = jnp.minimum(1., abs(z))
        down = (1.-f)*zero + f*jnp.where(z >= 0., attr, rep)
        up = (1.-f)*zero + f*jnp.where(z >= 0., rep, attr)
        return emit(z) + ion*up-down, down

    deficit = zero*(1.-ion)
    d = emit(jnp.zeros_like(tau))-deficit
    lo = jnp.where(d < 0., -2.-6.*tau, 0.)
    # Once these groups stop emitting, the remaining current cannot
    # balance collection. Dark high-energy bins must not widen the bracket.
    floor = deficit/jnp.maximum(1, (light > 0.).sum(-1))
    limit = jnp.where(light > floor[..., None], 1./inverse-1., 0.).max(-1)
    hi = jnp.minimum(tau*jnp.maximum(d, 0.), limit)

    def bisect(_, bounds):
        lo, hi = bounds
        # Bisect positive brackets in log(Z + max(1, tau)).
        scale = jnp.maximum(1., tau)+jnp.maximum(0., lo)
        span = jnp.where(lo >= 0., (hi-lo)/scale, 0.)
        z = lo+(hi-lo)/(1.+jnp.sqrt(1.+span))
        higher = currents(z)[0] > 0.
        return jnp.where(higher, z, lo), jnp.where(higher, hi, z)

    lo, hi = jax.lax.fori_loop(0, 6, bisect, (lo, hi))
    z = .5*(lo+hi)
    balance, capture = currents(z)
    w = jnp.maximum(1., jnp.sqrt(tau))
    right, left = currents(z+w)[0], currents(z-w)[0]
    diff = jnp.maximum(left-right, 1.e-100)
    variance = 2.*w*capture/diff
    root = jnp.clip(z+2.*w*balance/diff, lo, hi)
    mean = root+(variance/w)*(left+right-2.*balance)/diff

    # Detailed balance on {-1, 0, 1} bounds the second moment from below.
    # Any omitted state has Z² >= 4. This matters most for small grains.
    down1 = (1.+1./tau)*(1.+jnp.sqrt(2./(tau+2.)))
    up_minus1 = ion*down1+light.sum(-1)
    neutral = up_minus1/(zero+up_minus1*(1.+(d+zero)/down1))
    return mean, jnp.maximum(variance, 1.-neutral-mean**2)


class Drag(NamedTuple):
    """Coefficients for Coulomb slowing by H, He, metals and electrons."""

    strength: jax.Array       # cm³/s by grain cohort
    weighted: jax.Array       # n q² sqrt(m/m_H) [cm⁻³] by gas component
    inverse: jax.Array        # 9 pi m / (128 kT) [s²/cm²] by gas component

    def rate(self, slip):
        """Extra inverse stopping time [s⁻¹] at the equivalent direct-drag speed."""
        factor = 1.+jnp.square(slip)[..., None]*self.inverse[..., None, :]
        return self.strength*jnp.sum(self.weighted[..., None, :]*factor**-1.5, -1)


def coefficients(model, net, state, supply, flux, T, n):
    """Estimate drag from scalar photon flux, T [K] and ionic densities n [cm⁻³].

    Supply table(model) and photons cm⁻² s⁻¹ per group. Approximate the
    surface potential of sub-nm grains by that of a 1 nm sphere.
    """
    real = radius(model, state)
    a = jnp.maximum(real, 1.e-7)
    kT = K_B*jnp.maximum(jnp.asarray(T), 1.)[..., None]
    m = jnp.asarray(model.atomic_mass)[net.element]
    q = net.electrons/jnp.where(net.weight > 0., net.weight, 1.)
    ne = (n @ q)[..., None]
    electrons = -.5*jnp.maximum(ne, 1.e-50)*jnp.expm1(-a/1.e-7)
    ion = (n @ (q*jnp.sqrt(M_E/m)))[..., None]/electrons
    light = _current(model, supply, a, flux)/(electrons*jnp.sqrt(8.*kT/(np.pi*M_E)))[..., None]
    work = jnp.where(model.material == 0, 4.4, 8.)[:, None]
    width = _width(a[..., None], work, model.photon/EV)
    barrier = E2/(EV*a[..., None])
    tau = a*kT/E2
    z, var = _moments(tau, ion, light, barrier/jnp.maximum(barrier, width))

    # Use one Coulomb logarithm and rms potential for all ion charges.
    phi2 = (z*z+var)/tau**2
    charges = ne+(n @ (q*q))[..., None]
    debye2 = kT/(4.*np.pi*E2*jnp.where(charges > 0., charges, 1.))
    log = jnp.maximum(0., .5*jnp.log(debye2/(a*a*(1.+phi2/9.))))
    strength = .5*phi2*log*jnp.sqrt(8.*kT*M_H/np.pi)
    strength /= model.density*jnp.where(real > 0., real, a)

    w = n*(q*q*jnp.sqrt(m/M_H))
    Z = net.atomic_numbers[net.element]
    metal = w @ (Z > 2)
    mean = (w @ (m*(Z > 2)))/jnp.where(metal > 0., metal, 1.)
    weighted = jnp.stack((w @ (Z == 1), w @ (Z == 2), metal, ne[..., 0]*np.sqrt(M_E/M_H)), -1)
    mass = jnp.stack(jnp.broadcast_arrays(M_H, 4.*M_H, mean, M_E), -1)
    return Drag(strength, weighted, (9.*np.pi/128.)*mass/kT)
