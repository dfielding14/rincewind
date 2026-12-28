"""Direct drag and sputtering at a prescribed grain–gas slip speed (cgs).

These are test-grain diagnostics. The wind evolves comoving grains.
See docs/dust.md for the projectile and material assumptions.
"""

import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import EV, K_B, M_H
from .change import sputtering as thermal
from .thermal import M_E


def stopping_time(radius, density, nH, T, slip=0., *, nHe, ne=0., nH2=0.):
    """Instantaneous w/|dw/dt| [s] for a compact, neutral sphere.

    Radius [cm], solid density [g/cm³], gas densities [cm⁻³], T [K]
    and slip [cm/s] broadcast together. H, H₂, He and electrons transfer
    their full incident momentum. nH excludes hydrogen in molecules.
    A vacuum gives infinite stopping time.
    """
    heat = (128.*K_B/(9.*np.pi))*jnp.asarray(T)
    w2 = jnp.square(slip)

    def momentum(m):
        return m*jnp.sqrt(w2 + heat/m)

    rate = nH*momentum(M_H) + nHe*momentum(4.*M_H) + ne*momentum(M_E)
    rate += nH2*momentum(2.*M_H)
    column = (4./3.)*jnp.asarray(radius)*density
    return jnp.where(rate > 0., column/jnp.where(rate > 0., rate, 1.), jnp.inf)


# Nozawa et al. (2006), Tables 2 and 4, for C and MgSiO3.
# Binding energy [eV], mean Z, mass number, yield coefficient, density.
_TARGETS = np.array([[4., 6., 12., .61, 2.26], [6., 10., 20., .10, 3.18]])
_X, _W = np.polynomial.legendre.leggauss(32)
_Q2 = (4.80320471e-10)**2/EV  # squared elementary charge [eV cm]


def _projectile(target, z, mass, T, w):
    """Moving minus stationary radius loss coefficient [cm⁴/s]."""
    U, Z, M, K, density = target
    mu = M/mass
    g = 4.*mu/(1.+mu)**2
    threshold = U*jnp.where(mu >= 1./.3, 1./(g*(1.-g)), 8./jnp.cbrt(mu))
    screening = (.885*.529e-8)/jnp.sqrt(Z**(2./3.) + z**(2./3.))
    charge = z*Z*_Q2
    energy_scale = charge*(1.+1./mu)/screening
    cross = 4.*np.pi*screening*charge/(1.+mu)
    alpha = .3*(mu-.6)**(2./3.)  # all four pairs have mu > 1
    norm = (4.2e14*cross/U)*alpha/(1.+K*mu)

    def yield_at(E):
        E = jnp.maximum(E, threshold)
        r = E/energy_scale
        s = jnp.sqrt(r)
        stopping = 3.441*s*jnp.log(r+2.718)/(1.+6.35*s+r*(6.882*s-1.708))
        ratio = threshold/E
        return norm*stopping*(1.-ratio**(2./3.))*(1.-ratio)**2

    kT = (K_B/EV)*jnp.where(T > 0., T, 1.)
    b = jnp.sqrt(2.*EV*kT/(mass*M_H))

    def average(s):
        # Integrate in projectile speed x=v/b within seven widths of s=w/b.
        lo = jnp.clip(jnp.sqrt(threshold/kT)-s, -7., 7.)
        half = (7.-lo)*.5
        offset = 7. + half*(_X-1.)
        x = s+offset
        angular = -jnp.expm1(-4.*x*s)/jnp.where(s > 0., s, 1.)
        angular = jnp.where(s > 0., angular, 4.*x)
        rate = x*x*angular*jnp.exp(-offset**2)*yield_at(kT*x*x)
        return (half*b/np.sqrt(np.pi))*jnp.sum(_W*rate, axis=-1, keepdims=True)

    difference = average(w/b) - average(0.)
    beam = w*yield_at(.5*(mass*M_H/EV)*w*w)
    return (M*M_H/(2.*density))*jnp.where(T > 0., difference, beam)


def sputtering(model, nH, T, slip, *, nHe):
    """Positive radius loss [cm/s] including thermal and H/He drift impacts.

    Gas densities [cm⁻³] and T [K] index phases. Slip [cm/s] is a scalar
    or ends in a cohort axis, with length one for a common phase speed.
    The signed correction vanishes at zero slip. Use the result as the
    total rate, including the model's sputtering multiplier.
    """
    target = jnp.asarray(_TARGETS)[model.material].T[..., None]
    temp = jnp.asarray(T)[..., None, None]
    speed = jnp.abs(jnp.asarray(slip))[..., None]
    H = _projectile(target, 1., 1., temp, speed)[..., 0]
    He = _projectile(target, 2., 4., temp, speed)[..., 0]
    correction = jnp.asarray(nH)[..., None]*H + jnp.asarray(nHe)[..., None]*He
    correction = jnp.where(jnp.asarray(slip) == 0., 0., correction)
    return jnp.maximum(0., thermal(model, nH, T) + model.sputter*correction)
