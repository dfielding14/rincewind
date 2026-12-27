"""Isotropic turbulent energy and outer scale in a gamma = 5/3 gas.

Each row of U contains mass, momentum, total energy and wind mass.
Each row of KL contains turbulent energy K and its first length moment
K L. K is included in U[:, 2]. Use consistent units, e.g. g, cm and s.
"""

from dataclasses import dataclass
from math import isfinite

import jax
import jax.numpy as jnp

from . import bounded
from .turbulence import eligible


@dataclass(frozen=True)
class Cascade:
    """Direct stellar power fraction, driving length and closure coefficients."""

    fraction: float = 0.
    length: float = 0.
    decay: float = 1.25
    growth: float = 0.
    mixing: float = 0.

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0. for x in vars(self).values()):
            raise ValueError("Use finite, nonnegative cascade parameters")
        if self.fraction >= 1. or (self.fraction > 0. and self.length == 0.):
            raise ValueError("Require fraction < 1 and a positive driving length for stellar stirring")


def inject(energy, length):
    """Allocate part of an existing energy input to eddies of size length."""
    return jnp.stack((energy, energy*length), axis=-1)


def fields(mass, KL):
    """Specific turbulent energy [erg/g] and energy-weighted outer scale [cm]."""
    energy, moment = KL.T
    return energy/mass, moment/jnp.where(energy > 0., energy, 1.)


def speed(k, length, scale=None):
    """Three-dimensional rms speed, optionally extrapolated below the outer scale."""
    rms = jnp.sqrt(2.*k)
    if scale is None:
        return rms
    ratio = scale/jnp.where(length > 0., length, 1.)
    return rms*jnp.cbrt(jnp.minimum(ratio, 1.))


def decay(model, mass, KL, dt):
    """Exact drag and eddy growth at fixed volume. Lost K becomes heat in U."""
    b = model.decay + model.growth
    if b == 0.:
        return KL, jnp.zeros_like(mass)
    k, length = fields(mass, KL)
    turnover = dt*jnp.sqrt(2.*k)/jnp.where(length > 0., length, 1.)
    t = jnp.log1p(b*turnover)/b
    exponent = -2.*model.decay*t
    energy = KL[:, 0]*jnp.exp(exponent)
    moment = KL[:, 1]*jnp.exp(exponent + model.growth*t)
    return jnp.stack((energy, moment), axis=-1), -KL[:, 0]*jnp.expm1(exponent)


def _invariants(mass, volume, KL):
    """Extensive adiabatic invariants Q and Q ρ^(1/3) L."""
    _, length = fields(mass, KL)
    Q = volume*(KL[:, 0]/volume)**.6
    return jnp.stack((Q, Q*jnp.cbrt(mass/volume)*length), axis=-1)


def _transfer(g, mass, inventory, moved):
    """Advect Q, its scale moment B, K and K L with the gas mass flux."""
    y = jnp.column_stack((mass, inventory))/g.volume[:, None]
    Q = inventory[:, 0]
    scale = inventory[:, 1]/jnp.where(Q > 0., Q, 1.)
    y = y.at[:, 2].set(scale)
    jump = jnp.diff(y, axis=0)
    # The scale B/Q = ρ^(1/3) L is undefined in a quiet cell.
    active = (Q[:-1] > 0.) & (Q[1:] > 0.)
    jump = jump.at[:, 2].set(jnp.where(active, jump[:, 2], 0.))
    gradient = jump/jnp.diff(g.center)[:, None]
    a, b = gradient[:-1], gradient[1:]
    slope = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))

    def extrapolate(r):
        face = y+(r-g.center)[:, None]*slope
        face = face.at[:, 2].multiply(face[:, 1])
        return face[:, 1:]/face[:, :1]

    lo, hi = extrapolate(g.edge[:-1]), extrapolate(g.edge[1:])
    removed = (hi*jnp.maximum(moved[1:, None], 0.)
               - lo*jnp.minimum(moved[:-1, None], 0.))
    safe = jnp.all(removed <= inventory, axis=1, keepdims=True)
    # Keep B/Q within neighboring scales also in the material left behind.
    gap = jnp.pad(jnp.minimum(abs(jump[1:, 2]), abs(jump[:-1, 2])), 1)
    reach = jnp.maximum(g.center-g.edge[:-1], g.edge[1:]-g.center)
    sent = removed[:, 0]
    safe &= (sent*reach*abs(slope[:, 2]) <= (Q-sent)*gap)[:, None]
    avg = inventory/mass[:, None]
    lo, hi = jnp.where(safe, lo, avg), jnp.where(safe, hi, avg)
    left = jnp.vstack((lo[0], hi))
    right = jnp.vstack((lo, hi[-1]))
    return moved[:, None]*jnp.where(moved[:, None] >= 0., left, right)


def advect(g, U, KL, flow, dt, next_volume, original=None, *, added_mass=None,
           reservoir=False, faces=False):
    """Advect adiabatic invariants with RK2 on fixed or moving cells.

    Pass (grid, U, KL) from the start of the step as original in stage 2.
    The returned KL then includes RK averaging. Average the two stages'
    outward transfers and cell work separately. Work includes the change
    of turbulent energy due to numerical mixing in the advection scheme.
    Pass the integrated stage-2 mass source as added_mass to dilute the
    energy without changing the eddy size. Add stirring outside RK.
    Set faces=True for transfer through every face and reservoir=True
    for quiet inflow at both boundaries.
    """
    mass = U[:, 0]
    moved = dt*flow
    s = _invariants(mass, g.volume, KL)
    F = _transfer(g, mass, jnp.column_stack((s, KL)), moved)
    if reservoir:
        F = F.at[0].set(jnp.where(moved[0] > 0., 0., F[0]))
        F = F.at[-1].set(jnp.where(moved[-1] < 0., 0., F[-1]))
    s = s-jnp.diff(F[:, :2], axis=0)
    mass = mass-jnp.diff(moved)
    if original is not None:
        g0, U0, KL0 = original
        m0 = U0[:, 0] if added_mass is None else U0[:, 0]+added_mass
        s = .5*(s+_invariants(m0, g0.volume, KL0))
        mass = .5*(mass+m0)
    Q, B = s.T
    energy = next_volume*(Q/next_volume)**(5./3.)
    length = B/jnp.where(Q > 0., Q, 1.)*jnp.cbrt(next_volume/mass)
    change = energy-KL[:, 0]
    if original is not None:
        change += energy-KL0[:, 0]
    transfer = F[:, 2:] if faces else F[-1, 2:]-F[0, 2:]
    return inject(energy, length), transfer, change+jnp.diff(F[:, 2])


def pressure_limit(before, after, fraction=0.):
    """Bound the turbulent share of pressure after hydro, returning KL and lost K.

    Supply (grid, U, KL) before and after both stages and the fraction
    of the local source power in eddies. Equal adiabatic indices imply
    a maximum principle for the fraction during hydro. Cooling, heating
    and cloud exchange must be split off before applying this test.
    """
    def internal(g, U):
        return U[:, 2]-U[:, 0]*g.phi-.5*U[:, 1]**2/U[:, 0]

    g0, U0, KL0 = before
    g, U, KL = after
    share = jnp.maximum(KL0[:, 0]/internal(g0, U0), fraction)
    upper = jax.lax.reduce_window(share, 0., jax.lax.max, (5,), (1,), "SAME")
    energy = jnp.minimum(KL[:, 0], upper*jnp.maximum(internal(g, U), 0.))
    kept = energy/jnp.where(KL[:, 0] > 0., KL[:, 0], 1.)
    return jnp.column_stack((energy, kept*KL[:, 1])), KL[:, 0]-energy


def links(model, g, U, KL, allowed=None):
    """Specific (heat, k, k L), conductance and caps at interior faces."""
    mass = U[:, 0]
    rho = mass/g.volume
    v = U[:, 1]/mass
    internal = U[:, 2]/mass - g.phi - .5*v*v
    k, length = fields(mass, KL)
    y = jnp.column_stack((internal-k, KL/mass[:, None]))
    active = eligible(rho, (2./3.)*rho*internal, v, None)
    if allowed is not None:
        active &= allowed
    rms = jnp.where(active, jnp.sqrt(2.*k), 0.)
    # Both cells must already carry turbulence. A compact wake cannot
    # diffuse into a pristine stream, even if the shock guard misses it.
    u = jnp.minimum(rms[:-1], rms[1:])
    area = g.area[1:-1]
    r = g.edge[1:-1]
    resistance = (r-g.center[:-1])/rho[:-1] + (g.center[1:]-r)/rho[1:]
    link = area*model.mixing*u*.5*(length[:-1]+length[1:])/resistance
    rate = area*u*jnp.minimum(rho[:-1], rho[1:])/jnp.sqrt(3.)
    cap = rate[:, None]*jnp.maximum(y[:-1], y[1:])
    return y, link, cap


def powers(model, g, U, KL, allowed=None):
    """Instantaneous signed powers and caps on all faces in the dt → 0 limit."""
    y, link, cap = links(model, g, U, KL, allowed)
    jump = -jnp.diff(y, axis=0)
    bound = jnp.where(jump != 0., cap/jnp.where(jump != 0., abs(jump), 1.), jnp.inf)
    rate = jnp.minimum(link, bound.min(axis=1))
    power = rate[:, None]*jump
    return dict(turbulent_blocked=jnp.pad(rate == 0., (1, 1), constant_values=True),
                turbulent_heat_cap=jnp.pad(cap[:, 0], (1, 1)),
                turbulent_k_cap=jnp.pad(cap[:, 1], (1, 1)),
                turbulent_power=jnp.pad(power[:, 0], (1, 1)),
                turbulent_k_power=jnp.pad(power[:, 1], (1, 1)))


def step(model, g, U, KL, dt, allowed=None):
    """Return U, KL, integrated face transfers of heat and K, and K dissipated."""
    mass = U[:, 0]
    if model.mixing == 0.:
        KL, heat = decay(model, mass, KL, dt)
        return U, KL, jnp.zeros((len(U)+1, 2)), heat
    KL, first = decay(model, mass, KL, .5*dt)
    y, link, cap = links(model, g, U, KL, allowed)
    _, transfer = bounded.exchange(y, mass, link, cap, dt)
    U = U.at[:, 2].add(-jnp.diff(transfer[:, :2].sum(axis=1)))
    KL = KL - jnp.diff(transfer[:, 1:], axis=0)
    KL, last = decay(model, mass, KL, .5*dt)
    return U, KL, transfer[:, :2], first+last
