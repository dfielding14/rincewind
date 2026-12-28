"""How much hot and cold material each trial mixture or stream receives."""

from dataclasses import dataclass
from math import isfinite, isclose
from statistics import NormalDist

import jax.numpy as jnp

from .physics import GAMMA


def speed_ratio(s, law):
    """Normal velocity behind an unresolved shock divided by incident speed."""
    if not getattr(law, "postshock", False):
        return 1.
    mach2 = s.slip**2/(GAMMA*s.pressure/s.rho)
    return .25 + .75/jnp.maximum(1., mach2)


def hot_fraction(s, clouds):
    """Hot mass fraction of each blend at common thermal pressure.

    A normal shock converts part of the incident kinetic energy to hot
    enthalpy. The cloud keeps its temperature. The square root of the
    enthalpy ratio sets the relative mass supply at the interface.
    """
    ratio = s.temperature_ratio
    law = clouds.law
    if getattr(law, "postshock", False):
        b = speed_ratio(s, law)
        ratio = ratio + .5*(1.-b*b)*s.slip**2*((GAMMA-1.)/GAMMA)/s.temperature
    hot, cold = clouds.f_cool, clouds.f_mix*jnp.sqrt(ratio)
    if getattr(law, "n_paths", 1) > 1:
        h, c = law.ratios.weights(s.M.ndim)
        hot, cold = hot*h, cold*c
    return hot/jnp.where(hot+cold > 0., hot+cold, 1.)


@dataclass(frozen=True)
class MixingRatios:
    """Fractions of resident and entrained mass in each mixture.

    Each donor's fractions must sum to one. For example, cold=(.5, .5)
    and hot=(.05, .95) leave the total supply unchanged and give the
    second group 19 times as much new wind material per gram stripped.
    """

    cold: tuple = (1.,)
    hot: tuple = (1.,)

    def __post_init__(self):
        for name in ("cold", "hot"):
            fractions = tuple(float(x) for x in getattr(self, name))
            if (not all(0. <= x <= 1. for x in fractions)
                    or not isclose(sum(fractions), 1., rel_tol=1.e-12)):
                raise ValueError("Each donor needs nonnegative fractions summing to one")
            object.__setattr__(self, name, tuple(x/sum(fractions) for x in fractions))
        if len(self.cold) != len(self.hot) or any(c+h == 0. for c, h in zip(self.cold, self.hot)):
            raise ValueError("Each mixture needs fractions for both donors and a nonzero supply")

    @classmethod
    def lognormal(cls, sigma, groups):
        """Bin a lognormal hot/stripped mass ratio at fixed mean supply.

        Sigma is the standard deviation of the natural log of the ratio,
        weighted by stripped mass. Both donor integrals are exact in each
        bin. The boundaries favor ratios supplied by both donors.
        """
        if not isfinite(sigma) or sigma < 0. or not isfinite(groups) or int(groups) != groups or groups < 1:
            raise ValueError("Choose a nonnegative width and a positive integer group count")
        normal = NormalDist()
        z = [normal.inv_cdf(i/groups) for i in range(1, int(groups))]

        def masses(shift):
            cut = [0., *(normal.cdf(x+shift) for x in z), 1.]
            return tuple(b-a for a, b in zip(cut, cut[1:]))

        return cls(masses(.5*sigma), masses(-.5*sigma))

    def weights(self, ndim):
        """Wind and cloud weights with a leading mixture axis."""
        shape = (-1,) + (1,)*ndim
        return jnp.asarray(self.hot).reshape(shape), jnp.asarray(self.cold).reshape(shape)

    def parents(self, streams):
        n, rest = divmod(streams, 1+len(self.cold))
        if rest or n == 0:
            raise ValueError("Each parent needs one unforced stream per mixture")
        return n

    def repeat(self, x):
        """Match parent values to their detached streams, group first."""
        return x if len(self.cold) == 1 else jnp.concatenate([x]*len(self.cold))

    def share(self, x, *, hot=False):
        """Divide a parent inventory or rate among mixtures."""
        if len(self.cold) == 1:
            return x
        fractions = self.hot if hot else self.cold
        w = jnp.asarray(fractions).reshape((-1,) + (1,)*x.ndim)
        return (w*x).reshape((-1, *x.shape[1:]))

    def collect(self, x):
        """Sum detached inventories or rates for each parent."""
        if len(self.cold) == 1:
            return x
        return x.reshape((len(self.cold), -1, *x.shape[1:])).sum(0)
