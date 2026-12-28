"""Cold-cloud number sources and binary event rates for a mass spectrum."""

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp

from .cloud_laws import TurbulentInterface, crushing_speed
from .clouds import Counts, TEMPERATURE_RTOL
from .physics import GAMMA


@dataclass(frozen=True)
class BreakupCoagulation:
    """Binary breakup on the crushing time and geometric pairwise mergers.

    fragment_efficiency is the breakup probability rate per crushing time
    far above the cutoff. collision_speed is a sticking-weighted mean
    relative speed of cloud pairs in code units. min_mass_fraction gives
    a daughter mass floor relative to launch mass. The destruction threshold
    always supplies a lower bound on that floor.
    """

    fragment_efficiency: float = 0.
    collision_speed: float = 0.
    min_mass_fraction: float = 0.

    def __post_init__(self):
        for name in ("fragment_efficiency", "collision_speed", "min_mass_fraction"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be nonnegative and finite")

    def _parent_mass(self, model):
        return 2 * max(self.min_mass_fraction, model.destroy_fraction) * model.mass

    def __call__(self, s, model, cooling):
        """Return gross shell counts per unit time and a relaxation frequency."""
        fragment = coagulate = frequency = jnp.zeros_like(s.N)
        if self.fragment_efficiency:
            cutoff = self._parent_mass(model)
            # At the cutoff the source vanishes but its one-sided derivative
            # w.r.t. N approaches -efficiency/tcc. Resolve that relaxation.
            frequency = jnp.where(s.mass > cutoff, self.fragment_efficiency / s.tcc, 0.)
            fragment = s.N * frequency * (1. - cutoff / jnp.maximum(s.mass, cutoff))
        if self.collision_speed:
            if s.volume is None:
                raise ValueError("collision_speed requires shell volumes. Pass volume=... to coupled_rates")
            # Cross section pi (2 R)^2. Each unordered pair removes one cloud.
            kernel = 4*jnp.pi * s.radius**2 * self.collision_speed
            coagulate = .5 * kernel * (s.N / s.volume) * s.N
        return Counts(fragment, coagulate, frequency)

    def limit_fragment(self, added, M, N, model):
        """Cap breakup using the updated mass, without deleting existing clouds."""
        room = jnp.maximum(M / self._parent_mass(model) - N, 0.)
        return jnp.minimum(added, room)


def _radiative_weight(s, speed, cooling):
    """Estimate sticking from two planar shocks at a common upstream pressure."""
    if cooling is None:
        return jnp.zeros_like(speed)
    T = jnp.where(s.present, s.temperature, cooling.cutoff)
    sound = jnp.sqrt(GAMMA*T)
    # At equal initial pressure both shocks have the same Mach number.
    piston = speed / (sound[:, None] + sound)
    b = .25*(GAMMA+1)*piston
    mach = b + jnp.sqrt(1. + b*b)
    transit = s.radius / sound
    duration = 2*jnp.minimum(transit[:, None], transit) / mach

    # Jump conditions on side j of pair (i,j). Compare the excess internal
    # energy per mass to what could radiate before either shock breaks out.
    jump = piston / mach
    heat = T*(jump + .5*GAMMA*piston**2)
    # Retain the common Mach number estimate under turbulent support or
    # finite pressure response, but cool at the actual upstream density.
    pressure = s.confining if s.cold_pressure is None else s.cold_pressure
    density = (pressure/T) / (1. - jump)
    capacity = duration*density*cooling.rate_at(T + (GAMMA-1)*heat)
    valid = s.present & (T >= cooling.cutoff*(1.-TEMPERATURE_RTOL)) & (heat > 0.)
    weight = jnp.where(valid, capacity, 0.) / jnp.where(valid, capacity+heat, 1.)
    return jnp.minimum(weight, jnp.swapaxes(weight, 0, 1))


@dataclass(frozen=True)
class Sectional:
    """Equal-mass binary splits and geometric mergers across cloud mass bins.

    fragment_efficiency is the split rate per effective crushing time.
    stick_probability bounds the fraction of encounters that merge.
    turbulent_speed is the unresolved rms relative speed of cloud pairs.
    radiative_sticking requires cooling of the shocked clouds to merge.
    See docs/pair-law.md for the assumptions and units.
    """

    sectional = True
    fragment_efficiency: float = 0.
    stick_probability: float = 0.
    turbulent_speed: float = 0.
    radiative_sticking: bool = False

    def __post_init__(self):
        for name in ("fragment_efficiency", "turbulent_speed"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not 0. <= self.stick_probability <= 1.:
            raise ValueError("stick_probability must be in [0, 1]")
        if not isinstance(self.radiative_sticking, bool):
            raise ValueError("radiative_sticking must be a boolean")

    def __call__(self, s, model, cooling):
        """Return split frequency [1/time] and symmetric pair kernel [volume/time]."""
        split = jnp.zeros_like(s.N)
        pair = jnp.zeros((len(s.N), *s.N.shape), dtype=s.N.dtype)
        if self.fragment_efficiency:
            speed = (model.law.speed(s) if isinstance(model.law, TurbulentInterface)
                     else crushing_speed(s.slip, s.sigma))
            cutoff = 2 * model.destroy_fraction * min(model.mass.masses)
            taper = 1. - cutoff / jnp.maximum(s.mass, cutoff)
            split = self.fragment_efficiency*taper*speed / (s.radius*jnp.sqrt(s.chi))
            split = jnp.where(s.active, split, 0.)
        if self.stick_probability:
            speed = jnp.hypot(s.vc[:, None] - s.vc, self.turbulent_speed)
            area = jnp.pi*(s.radius[:, None] + s.radius)**2
            pair = self.stick_probability*area*speed
            if self.radiative_sticking:
                pair *= _radiative_weight(s, speed, cooling)
            pair = jnp.where(s.present[:, None] & s.present, pair, 0.)
        return split, pair


POPULATIONS = {"breakup_coagulation": BreakupCoagulation, "sectional": Sectional}
