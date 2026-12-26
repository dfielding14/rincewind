"""Optional cold-cloud number sources. See docs/population.md for assumptions."""

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp

from .clouds import Counts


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


POPULATIONS = {"breakup_coagulation": BreakupCoagulation}
