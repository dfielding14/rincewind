"""Alternative local rates for pressure-confined clouds (see docs/cloud-laws.md)."""

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp
import numpy as np

from .clouds import Exchange, TEMPERATURE_RTOL, fb22
from .physics import GAMMA


def crushing_speed(slip, sigma, efficiency=.6):
    """Effective speed from Ghosh et al., arXiv:2510.03552, equation 5.

    sigma is the 3D rms speed in the ambient gas on the driving scale.
    efficiency is their positive f_mix, distinct from the FB22 area factor.
    """
    return jnp.hypot(slip, jnp.where(sigma >= 0., sigma/efficiency, jnp.nan))


@dataclass(frozen=True)
class TurbulentInterface:
    """FB22 gross transfers at a turbulence-modified crushing speed.

    mach sets a floor on the 3D ambient rms Mach number. Use zero with a
    resolved turbulent energy. Ram drag uses only the signed mean slip.
    See docs/interface-law.md for the calibration and its limits.
    """

    mach: float = 0.
    efficiency: float = .6

    def __post_init__(self):
        if not isfinite(self.mach) or self.mach < 0.:
            raise ValueError("mach must be nonnegative and finite")
        if not isfinite(self.efficiency) or self.efficiency <= 0.:
            raise ValueError("efficiency must be positive and finite")

    def ambient(self, s):
        """Ambient rms speed including the configured Mach floor."""
        sigma = s.sigma
        if self.mach:
            floor = self.mach*jnp.sqrt(GAMMA*s.temperature*s.temperature_ratio)
            sigma = jnp.where(sigma >= 0., jnp.maximum(sigma, floor), jnp.nan)
        return sigma

    def speed(self, s):
        return crushing_speed(s.slip, self.ambient(s), self.efficiency)

    def mixing_rate(self, s, model):
        """Inverse eddy time. Rebuild it so ambient motions enter only once."""
        return model.f_turb*jnp.where(s.active, self.speed(s)/s.radius, 0.)

    def __call__(self, s, model, cooling):
        inv_mix = self.mixing_rate(s, model)
        return fb22(s._replace(inv_mix=inv_mix), model, cooling)


@dataclass(frozen=True)
class MixingParcel(TurbulentInterface):
    """Competing cooling and escape of gas mixed at the geometric mean T.

    residence is the mean escape time in eddy times. Equal f_mix and
    f_cool imply sqrt(T_hot/T_cold) of cold mass per unit hot mass.
    cooling_path uses the time from mixed to cold at constant pressure
    for the cooling probability. Supply s.inv_capture to override it.
    Only material changing reservoirs contributes to the gross transfers.
    See docs/interface-law.md for the assumptions and empirical tests.
    """

    residence: float = 5.
    stretch: float = 0.
    cooling_path: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.residence) or self.residence <= 0.:
            raise ValueError("residence must be positive and finite")
        if not isfinite(self.stretch) or self.stretch < 0.:
            raise ValueError("stretch must be nonnegative and finite")
        if not isinstance(self.cooling_path, bool):
            raise ValueError("cooling_path must be a boolean")

    def stretch_rate(self, s, grow, loss):
        """Production of excess area relative to spheres [1/time]."""
        sigma = self.ambient(s)
        eddy = sigma*jnp.cbrt(s.radius/jnp.maximum(s.radius, s.driving_length))
        cold = jnp.sqrt(GAMMA*s.temperature)
        mixed = cold*s.temperature_ratio**.25
        agitation = jnp.hypot(s.slip, eddy)
        limit = jnp.hypot(cold, jnp.minimum(sigma, mixed))
        fraction = grow/jnp.where(grow+loss > 0., grow+loss, 1.)
        return self.stretch*fraction*jnp.minimum(agitation, limit)/s.radius

    def __call__(self, s, model, cooling):
        mix = self.mixing_rate(s, model)
        cool = s.inv_cool
        capture = s.inv_capture
        if capture is None and self.cooling_path:
            if cooling is None:
                raise ValueError("cooling_path requires a cooling table or an inv_capture field")
            mixed = s.temperature*jnp.sqrt(s.temperature_ratio)
            path = isobaric_time(s.temperature, mixed, s.pressure, cooling)
            capture = 1./jnp.where(path > 0., path, jnp.inf)
        capture = cool if capture is None else jnp.where(cool > 0., capture, 0.)
        escape = mix/self.residence
        total = jnp.where(escape+capture > 0., escape+capture, 1.)
        # mix * max(1, (cool/mix)^.25), regular at zero shear and cooling.
        root = jnp.sqrt(mix)
        rate = jnp.maximum(mix, root*jnp.sqrt(root*jnp.sqrt(cool)))
        # Hot supply uses area times ambient density. Parcel enthalpy
        # fixes the mass ratio even when density and temperature contrasts differ.
        supply = 3*s.M/s.chi * rate
        if self.stretch:
            supply *= s.shape
        hot = model.f_cool*supply
        cold = model.f_mix*supply*jnp.sqrt(s.temperature_ratio)
        return Exchange(hot*(capture/total), cold*(escape/total), s.drag)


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
        if self.f_sat == 0. or (cooling is None and s.inv_cold is None):
            return shear

        # Use the cooling-side limit at Tc = cutoff. Gas stays at the floor,
        # but the layer immediately above Tc can still radiate.
        Tc = s.temperature
        if s.inv_cold is None:
            inv_cold = (GAMMA-1)/factor * (s.confining/Tc) * cooling.rate_at(Tc)/Tc
            inv_cold = jnp.where(Tc >= cooling.cutoff*(1.-TEMPERATURE_RTOL), inv_cold, 0.)
        else:
            inv_cold = s.inv_cold/factor
        inv_cold = jnp.where(s.inv_cool > 0., inv_cold, 0.)
        cs = jnp.sqrt(GAMMA*Tc)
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
        mach = jnp.abs(s.slip)/jnp.sqrt(GAMMA*s.temperature*s.temperature_ratio)
        loss = s.M/s.tcc/(self.a*jnp.sqrt(1.+mach))
        return Exchange(base.grow, loss, base.drag)


@dataclass(frozen=True)
class FB22Net:
    """Control experiment retaining only the net FB22 mass transfer."""

    def __call__(self, s, model, cooling):
        base = fb22(s, model, cooling)
        net = base.grow-base.loss
        return Exchange(jnp.maximum(net, 0.), jnp.maximum(-net, 0.), base.drag)


def _path_piece(low, high, knot, rate, slope, xp):
    """Integral of T²/Lambda(T) d ln T on one power-law segment."""
    width = xp.log1p((high-low)/low)
    a = 2.-slope
    scale = xp.where(a == 0., width, xp.expm1(a*width)/xp.where(a == 0., 1., a))
    return knot**2/rate * (low/knot)**a * scale


def isobaric_time(low, high, pressure, cooling):
    """Time to cool from high to low at fixed thermal pressure, in solver units.

    Integrate gamma/(gamma-1) T²/[P Lambda(T)] d ln T with T=P/rho.
    The table extends its last slope. Return infinity below the cutoff or
    without cooling, zero for an empty accessible interval.
    """
    low, high, pressure = jnp.broadcast_arrays(low, high, pressure)
    if cooling is None:
        return jnp.full(low.shape, jnp.inf)
    lo = jnp.maximum(low, cooling.cutoff)
    hi = jnp.maximum(lo, high)
    knots, rates, slopes = map(jnp.asarray, (cooling.T, cooling.rate, cooling.slope))

    def piece(left, right, i):
        return _path_piece(left, right, knots[i], rates[i], slopes[i], jnp)

    if len(cooling.slope) == 1:
        area = piece(lo, hi, 0)
    else:
        i = jnp.searchsorted(knots[1:-1], lo, side="right")
        j = jnp.searchsorted(knots[1:-1], hi, side="right")
        # Integrate both edges directly, even across a very narrow break.
        area = piece(lo, jnp.where(i == j, hi, knots[i+1]), i)
        area += piece(jnp.where(i == j, hi, knots[j]), hi, j)
        T = cooling.T
        full = _path_piece(T[:-1], T[1:], T[:-1], cooling.rate[:-1], cooling.slope, np)
        prefix = np.r_[0., np.cumsum(full)]
        if np.allclose(np.diff(prefix), full, rtol=1.e-12, atol=0.):
            prefix = jnp.asarray(prefix)
            area += jnp.where(j > i+1, prefix[j]-prefix[i+1], 0.)
        else:
            # A slow segment near the cutoff can erase entire later intervals.
            k = jnp.arange(len(full))
            between = (i[..., None] < k) & (k < j[..., None])
            area += jnp.sum(jnp.where(between, full, 0.), axis=-1)
    time = (GAMMA/(GAMMA-1))*area/jnp.where(hi > lo, pressure, 1.)
    return jnp.where(low >= cooling.cutoff*(1.-TEMPERATURE_RTOL), time, jnp.inf)


LAWS = {"dutta25": Dutta25, "ng24-loss": NG24Loss, "fb22-net": FB22Net,
        "turbulent-interface": TurbulentInterface, "mixing-parcel": MixingParcel}
