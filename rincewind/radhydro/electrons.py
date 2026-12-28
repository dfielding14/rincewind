"""Heat conduction in the diffuse plasma. Units are cgs throughout."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import jax
import jax.numpy as jnp

from .. import cascade
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import gas, occupied

M_E = 9.1093837e-28  # electron mass [g]


@dataclass(frozen=True)
class Spitzer:
    """Conduct heat through cells [left, right) beginning at start [s].

    f multiplies the classical conductivity. sqrt(f) times saturation
    multiplies the electron free-streaming limit. Compare the smaller and
    larger adjacent limits with side='min' or 'max'. Ends are insulated.
    """

    f: float = 1.
    side: str = "min"
    coulomb: float = 30.
    saturation: float = 1.
    start: float = 0.
    left: int = 0
    right: int | None = None

    def __post_init__(self):
        if not (0. <= self.f <= 1. and self.side in ("min", "max")):
            raise ValueError("Use f in [0, 1] and side='min' or 'max'")
        if not all(isfinite(t) and t > 0. for t in (self.coulomb, self.saturation)):
            raise ValueError("Need a positive Coulomb logarithm and saturation factor")
        if not isfinite(self.start) or self.start < 0.:
            raise ValueError("Need a finite, nonnegative conduction start time")
        if not isinstance(self.left, Integral) or self.left < 0:
            raise ValueError("Need a nonnegative integer left cell index")
        if self.right is not None and (not isinstance(self.right, Integral)
                                       or self.right < self.left+2):
            raise ValueError("Conducting region needs at least two cells")


def plasma(g, net, U, ions, extra, model):
    """Heat capacity, temperature and electron density at fixed populations."""
    motions = 0.
    if extra is not None:
        hot, U = occupied.intrinsic(g, U, extra.cold, model.displacement, extra.cloud_V)
        g = occupied.open_area(g, hot) if model.displacement else hot
        motions = cascade.energy(extra.KL)
    electrons = ions @ net.electrons
    C = K_B*(electrons + ions @ net.weight)/(GAMMA-1.)
    thermal = gas.primitive_gas(g, U)[:, 2]*g.volume/(GAMMA-1.) - motions
    return g, C, thermal/C, electrons/g.volume


def links(g, model, T, ne):
    """Conductance [erg/s/K] and power limit [erg/s] at internal faces."""
    d = jnp.diff(T)
    mean = .5*(T[1:] + T[:-1])
    flat = abs(d) < 1.e-5*mean
    integral = jnp.diff(T**3.5)/(3.5*jnp.where(flat, 1., d))
    kappa = 1.84e-5*model.f/model.coulomb * jnp.where(flat, mean**2.5, integral)
    q = .4*ne*K_B*T*jnp.sqrt(2.*K_B*T/(jnp.pi*M_E))
    choose = jnp.minimum if model.side == "min" else jnp.maximum
    cap = model.saturation*model.f**.5 * choose(q[:-1], q[1:])
    G = kappa/jnp.diff(g.center)
    G *= cap/jnp.where(cap > 0., cap+G*abs(d), 1.)
    index = jnp.arange(1, len(T))
    inside = (index > model.left) & (index < (model.right or len(T)))
    area = jnp.where(inside, g.area[1:-1], 0.)
    return G*area, cap*area


def transfer(T, C, link, cap, theta):
    """Solve for energy crossing each face, positive outwards.

    link and cap are multiplied by the step duration. Energy gained by
    a cell is the negative difference of its two face transfers.
    """
    left = theta*link/C[:-1]
    right = theta*link/C[1:]
    scale = 1. + left + right
    rhs = -(link/scale)*jnp.diff(T)
    left, right = left/scale, right/scale

    def solve(active):
        fixed = active != 0
        a = jnp.pad(jnp.where(fixed, 0., -left), 1)
        b = jnp.pad(jnp.where(fixed, 0., -right), 1)
        y = jnp.pad(jnp.where(fixed, active*cap, rhs), 1)
        return jax.lax.linalg.tridiagonal_solve(a, jnp.ones_like(y), b, y[:, None])[:, 0]

    def limits(F, active):
        trial = rhs + left*F[:-2] + right*F[2:]
        # Hysteresis at machine precision avoids alternating at equality.
        tol = 1.e-13*(abs(rhs) + left*abs(F[:-2]) + right*abs(F[2:]))
        at = jnp.where(abs(trial) > cap, jnp.sign(trial), 0.)
        return jnp.where(abs(abs(trial)-cap) <= tol, active, at)

    def revise(state):
        n, F, active = state
        active = limits(F, active)
        return n+1, solve(active), active

    def more(state):
        n, F, active = state
        return (n < 12) & jnp.any(limits(F, active) != active)

    free = jnp.zeros_like(link)
    _, F, active = jax.lax.while_loop(more, revise, (0, solve(free), free))
    ok = jnp.all(limits(F, active) == active)
    return jnp.clip(F, -jnp.pad(cap, 1), jnp.pad(cap, 1)), ok


def diffuse(g, model, C, T, ne, dt):
    """Predict half a step, then solve for the full conservative transfer."""
    rate, cap = links(g, model, T, ne)
    first, ok = transfer(T, C, .5*dt*rate, .5*dt*cap, 1.)
    mid = T - jnp.diff(first)/C
    rate, cap = links(g, model, mid, ne)
    link = dt*rate
    # Time-center resolved faces. On stiff ones limit the explicit fraction
    # to keep the temperature a convex average of the original temperatures.
    load = (jnp.pad(link, (0, 1)) + jnp.pad(link, (1, 0)))/C
    theta = 1. - .5/jnp.maximum(1., jnp.maximum(load[:-1], load[1:]))
    final, valid = transfer(T, C, link, dt*cap, theta)
    return final, ok & valid


def step(g, net, opt, U, ions, extra, dt):
    """Move thermal energy, accounting for the work of confined clouds."""
    from . import buoyancy, multifluid

    hot, C, T, ne = plasma(g, net, U, ions, extra, opt.medium)
    heat, ok = diffuse(hot, opt.conduction, C, T, ne, dt)
    gain = -jnp.diff(heat)
    new = U.at[:, 2].add(gain)
    if extra is not None and opt.medium.clouds is not None:
        before = occupied.full(g, U, extra.cold, opt.medium.displacement, extra.cloud_V)
        previous = buoyancy.pressure(g, before)
        new, extra = multifluid.compress(g, new, extra, previous, opt.medium, initial=extra)
    return new, extra, heat, jnp.max(abs(gain)/(T*C)), ok
