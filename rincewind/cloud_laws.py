"""Alternative local rates for pressure-confined clouds (see docs/cloud-laws.md)."""

from dataclasses import dataclass
from math import isfinite, sqrt

import jax.numpy as jnp

from .clouds import Exchange, TEMPERATURE_RTOL, fb22
from .physics import GAMMA


@dataclass(frozen=True)
class Dutta25:
    """Inflow floor of Dutta, Sharma & Gronke (2025), equations 10 and C1.

    Defaults use their expanding-wind prescription. Zero length selects the
    current cloud radius. A positive length fixes the eddy scale in code units.
    Set isobaric=False to use the FB22 internal-energy cooling time throughout.
    """

    f_sat: float = .19
    isobaric: bool = True
    length: float = 0.

    def __post_init__(self):
        for name in ("f_sat", "length"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not isinstance(self.isobaric, bool):
            raise ValueError("isobaric must be a boolean")

    def __call__(self, s, model, cooling):
        factor = GAMMA if self.isobaric else 1.
        shear = fb22(s._replace(inv_cool=s.inv_cool/factor), model, cooling)
        Tc = model.temperature
        if cooling is None or Tc < cooling.cutoff*(1.-TEMPERATURE_RTOL) or self.f_sat == 0.:
            return shear

        # Use the cooling-side limit at Tc = cutoff. Gas stays at the floor,
        # but the layer immediately above Tc can still radiate.
        inv_cold = (GAMMA-1)/factor * (s.pressure/Tc) * cooling.rate_at(Tc)/Tc
        inv_cold = jnp.where(s.inv_cool > 0., inv_cold, 0.)
        cs = sqrt(GAMMA*Tc)
        length = self.length or s.radius
        vin = self.f_sat*cs*jnp.sqrt(jnp.sqrt(length*inv_cold/cs))
        floor = 3*model.f_cool*s.M*vin/(jnp.sqrt(s.chi)*s.radius)
        return Exchange(jnp.maximum(shear.grow, floor), shear.loss, shear.drag)


@dataclass(frozen=True)
class NG24Loss:
    """FB22 growth with Nikolis & Gronke (2024), equation 24, for loss.

    This hybrid keeps spherical geometry and FB22 drag. The stripping time
    is a*tcc*sqrt(1 + Mach_hot). It is independent of f_mix and f_turb.
    """

    a: float = 2.

    def __post_init__(self):
        if not isfinite(self.a) or self.a <= 0.:
            raise ValueError("a must be positive and finite")

    def __call__(self, s, model, cooling):
        base = fb22(s, model, cooling)
        mach = jnp.abs(s.slip)/jnp.sqrt(GAMMA*model.temperature*s.chi)
        loss = s.M/s.tcc/(self.a*jnp.sqrt(1.+mach))
        return Exchange(base.grow, loss, base.drag)


@dataclass(frozen=True)
class FB22Net:
    """Control experiment retaining only the net FB22 mass transfer."""

    def __call__(self, s, model, cooling):
        base = fb22(s, model, cooling)
        net = base.grow-base.loss
        return Exchange(jnp.maximum(net, 0.), jnp.maximum(-net, 0.), base.drag)


LAWS = {"dutta25": Dutta25, "ng24-loss": NG24Loss, "fb22-net": FB22Net}
