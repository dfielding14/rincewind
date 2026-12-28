"""Isotropic internal motions in pressure-confined clouds. Use cgs units."""

from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real

import jax
import jax.numpy as jnp

from . import cloud_skin
from .physics import GAMMA


@dataclass(frozen=True)
class CloudTurbulence:
    """Launch dispersion [cm/s, 1D] and dimensionless efficiencies.

    Dispersion is scalar or a tuple in the order of the streams.
    Drag heating is bounded by the available work times both drag and
    transmission/(1+sqrt(density contrast)). Unit transmission assigns the
    planar cold shock share to turbulence, an uncalibrated assumption.
    Capture redirects some of the slip power of condensing gas from
    prompt radiation into internal motions. See docs/cloud-internal.md.
    Collision redirects resolved merger energy into the product layers.
    At decay=1, the initial energy decay time is R/v_rms.
    Mixing sets the fraction of the one-way turbulent mass flux available
    for exchange between layers. Mixing length is in units of cloud radius.
    """

    dispersion: float | tuple = 0.
    drag: float = .02
    transmission: float = 1.
    decay: float = 1.
    capture: float = 0.
    collision: float = 0.
    mixing: float = 0.
    mixing_length: float = .1

    def __post_init__(self):
        v = self.dispersion
        if not isinstance(v, Real):
            v = tuple(v)
            object.__setattr__(self, 'dispersion', v)
        values = v if isinstance(v, tuple) else (v,)
        if not values or not all(isfinite(x) and x >= 0. for x in values):
            raise ValueError('Need finite nonnegative internal launch dispersions')
        if not (0. <= self.drag <= 1. and 0. <= self.transmission < inf
                and 0. <= self.decay < inf):
            raise ValueError('Check internal drag, transmission and decay coefficients')
        if not 0. <= self.capture <= 1.:
            raise ValueError('Capture stirring efficiency must be in [0, 1]')
        if not 0. <= self.collision <= 1.:
            raise ValueError('Collision stirring efficiency must be in [0, 1]')
        if not (0. <= self.mixing <= 1. and 0. < self.mixing_length <= 1.):
            raise ValueError('Need mixing in [0, 1] and mixing_length in (0, 1]')

    def injection(self, mass, weights):
        """Layer kinetic energy or injection rate for stream × shell masses."""
        s = jnp.reshape(jnp.asarray(self.dispersion), (-1, 1))
        return (1.5*s*s*mass)[..., None]*jnp.asarray(weights)

    def drive(self, chi, work, available):
        """Energy redirected from prompt hot heating, using the donor velocities."""
        f = jnp.minimum(self.drag, self.transmission/(1.+jnp.sqrt(chi)))
        return jnp.maximum(jnp.minimum(f*work, available), 0.)

    def capture_work(self, s, slip, mass):
        """Requested stirring energy [erg] from the supplied hot mass [g]."""
        root = jnp.sqrt(s.temperature_ratio)
        # Variance from independent encounters, limited by the sound speed
        # of the cooling mixture. Use the recoil-corrected donor velocities.
        variance = slip**2/(1.+root)
        sound2 = GAMMA*s.temperature*root
        return .5*self.capture*mass*variance*sound2/(sound2+variance)

    def incident(self, s, book):
        """Random kinetic energy supplied by capture during one exchange [erg]."""
        energy = self.capture_work(s, book.hstar-book.cstar, book.grow)
        eddies = getattr(book, "eddy_loss", book.dropout)
        available = jnp.maximum(book.radiation-eddies-book.partial, 0.)
        return jnp.minimum(energy, available)

    def heat(self, K, mass, radius, dt):
        """Dissipated energy [erg]. Exact decay at fixed mass and radius."""
        v = jnp.sqrt(2.*K / jnp.where(mass>0., mass, 1.))
        x = .5*self.decay*dt*v/jnp.where(radius>0., radius, 1.)
        return K*(-jnp.expm1(-2.*jnp.log1p(x)))


def compressed(K, H, after):
    """New K under thermal heating or cooling at fixed pressure."""
    ratio = jnp.where(after>0., H/jnp.where(after>0., after, 1.), 1.)
    return K*ratio**(GAMMA-1.)


def stirring_gain(K, H, source):
    """Increase in K from stirring, including isobaric expansion."""
    # Preserve the thermal adiabat and charge the entire source to H.
    increment = -jnp.expm1(-(GAMMA-1.)*jnp.log1p(source/jnp.where(H>0., H, 1.)))
    return source/GAMMA + (H/GAMMA-K)*increment


def stirred(K, H, source):
    """Return K after internal stirring, including isobaric expansion."""
    return K + stirring_gain(K, H, source)


def lower(K, H):
    """Turbulent enthalpy at zero thermal energy and constant pressure."""
    ratio = GAMMA*K/jnp.where(H>0., H, 1.)
    return H*ratio**(1./GAMMA)


def equilibrium(thermal, bound):
    """Return total H at target thermal enthalpy for fixed P and turbulent entropy.

    Solve H = thermal + bound (bound/H)^(2/3).
    Normalize by the upper bound, then solve for the cube root to avoid
    repeated fractional powers and overflow with astrophysical units.
    Newton descends from 1 to the unique root above 2^(-1/3).
    """
    total = thermal+bound
    b = bound/jnp.where(total>0., total, 1.)
    a = 1.-b
    c = b**GAMMA

    def step(_, x):
        z = x**3
        return x - (x*x*(z-a)-c)/(x*(5.*z-2.*a))

    x = jax.lax.fori_loop(0, 5, step, jnp.ones_like(b))
    return x**3*total


def retained(K, mass, grow, loss, skin):
    """Capture brings zero internal K. Stripping thermalizes K in diffuse gas."""
    if skin is None:
        _, old, _ = cloud_skin._weights(mass, grow-loss, loss, 0.)
        return K*old
    # Sweep the material that crosses moving radial boundaries. Use a zero
    # inflow concentration even if other classes are also shedding.
    _, _, base, initial, w, old, new, left, right = cloud_skin._outward(
        skin, mass, K[..., None], grow, loss)
    zero = jnp.zeros_like(base[..., 0, :])
    mean = cloud_skin._sweep(zero, base, (1.-w)*right, reverse=True)
    outer = jnp.concatenate((mean[..., 1:, :], zero[..., None, :]), axis=-2)
    incoming = left*jnp.roll(mean, 1, axis=-2) + right*outer
    k = (old*initial+new*incoming)[..., 0]
    return k*(mass+grow-loss)[..., None]*jnp.asarray(skin)


def carried(energy, mass, grow, loss, skin):
    """Keep the random enthalpy in the part of the inflow that survives.

    Give the incident enthalpy per layer for uniform deposition.
    With skin exchange, follow the same inward sweep as the ions.
    """
    end = jnp.maximum(0., mass+(grow-loss))[..., None]
    incoming = jnp.where(grow > 0., grow, 1.)[..., None]
    if skin is None:
        _, _, new = cloud_skin._weights(mass, grow-loss, grow, loss)
        return energy*jnp.clip(end*new/incoming, 0., 1.)
    zero = jnp.zeros_like(energy[..., None])
    _, _, *path = cloud_skin._outward(skin, mass, zero, grow, loss)
    _, fresh = cloud_skin._inward(jnp.ones_like(zero[..., 0, :]), *path)
    return energy*(end*fresh[..., 0]/incoming)


def shed(K, mass, grow, loss, skin):
    """Kinetic energy exported by stripping at a trial exchange fraction."""
    if skin is None:
        _, _, removed = cloud_skin._weights(mass, grow-loss, loss, 0.)
        return K.sum(-1)*removed[..., 0]
    # The area-skin inflow has zero K. The outward sweep therefore gives
    # its mean outflow concentration before any return sweep.
    base = cloud_skin._outward(skin, mass, K[..., None], grow, loss)[2]
    return loss*base[..., -1, 0]


def advance(model, K, H, gain, mass, radius, dt):
    """Stir between two exact decay steps. The layer axis is last."""
    before = model.heat(K, mass, radius, .5*dt)
    excited = stirred(K-before, H, gain)
    work = excited-(K-before)-gain
    volume = H.sum(-1, keepdims=True)
    expansion = gain.sum(-1, keepdims=True)/jnp.where(volume>0., volume, 1.)
    size = radius*jnp.cbrt(1.+expansion)
    after = model.heat(excited, mass, size, .5*dt)
    return excited-after, work, before+after
