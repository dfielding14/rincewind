"""Split steps for spherical radiation hydrodynamics. All quantities are cgs."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..physics import GAMMA
from . import coupling, gas


@dataclass(frozen=True)
class Options:
    mode: str = "nei"
    self_light: bool = True
    cfl: float = .4
    change: float = .1
    field_tol: float = 1.e-6
    comoving: bool = False
    light_travel: bool = False
    max_step: float = float("inf")
    temperature_floor: float = 0.


class State(NamedTuple):
    time: float
    cap: float
    U: jax.Array
    ions: jax.Array
    flux: jax.Array
    initial: jax.Array
    source: jax.Array
    boost: jax.Array
    out: jax.Array
    energy: jax.Array
    photons: jax.Array
    steps: int
    rejected: int
    sweeps: int
    shielded: jax.Array
    stored: tuple | None = None
    floor_heat: float = 0.


class Inputs(NamedTuple):
    grid: gas.Grid
    plasma: tuple
    chords: tuple
    history: tuple
    background: jax.Array
    injected: jax.Array | None
    curve: tuple | None
    screen: jax.Array | None


def forcing(history, time):
    """Linear interpolation in age with constant continuation at both ends."""
    t, table = history
    if len(t) == 1:
        row = table[0]
    else:
        i = jnp.clip(jnp.searchsorted(t, time)-1, 0, len(t)-2)
        w = jnp.clip((time-t[i])/(t[i+1]-t[i]), 0., 1.)
        row = (1-w)*table[i] + w*table[i+1]
    return row[0], row[1], row[2:]


def trial(p, opt, s, dt):
    g, net = p.grid, p.plasma
    mass, power, stars = forcing(p.history, s.time+.5*dt)
    U, ions, added, out, boost = gas.step(
        g, net, s.U, s.ions, dt, mass, power, p.injected, opt.comoving)
    rho, _, pressure, wind = gas.primitive_gas(g, U).T
    good = jnp.all((rho > 0.) & (pressure > 0.) & (wind >= -1.e-9) & (wind <= 1+1.e-9))
    x = ions/U[:, :1]
    good &= jnp.all(x >= -1.e-14)
    x = jnp.maximum(0., x)
    if opt.mode == "cie":
        y, field, error, count = coupling.dark(g, net, rho, pressure, x, p.curve)
    else:
        y, field, error, count = coupling.illuminated(
            g, net, p.chords, opt, rho, pressure, x, s.flux, dt, stars,
            p.background, s.stored, p.screen)
    U, ions, change, budget = coupling.update(g, net, U, ions, y, dt, field, opt.mode == "nei")
    floor_heat = s.floor_heat
    if opt.temperature_floor > 0.:
        U, heat = coupling.minimum_temperature(g, net, U, ions, opt.temperature_floor)
        floor_heat += heat.sum()
    good &= (error <= opt.field_tol) & (change <= opt.change)
    good &= jnp.all(jnp.isfinite(U)) & jnp.all(jnp.isfinite(ions))
    good &= jnp.all(gas.primitive_gas(g, U)[:, 2] > 0.)
    # Near thermal balance, taking the full ratio can alternate between
    # doubling the step and rejecting it. Dampen the response in log dt.
    ratio = .85*opt.change/jnp.maximum(change, 1.e-30)
    cap = dt*jnp.minimum(2., jnp.sqrt(ratio))
    new = s._replace(time=s.time+dt, cap=cap, U=U, ions=ions, flux=field.flux,
                     source=s.source+added, out=s.out+out, boost=s.boost+boost,
                     energy=s.energy+budget, photons=s.photons+dt*field.photons,
                     shielded=s.shielded+dt*field.shielded, stored=field.stored,
                     floor_heat=floor_heat, steps=s.steps+1, sweeps=s.sweeps+count)
    retry = s._replace(cap=.5*dt, rejected=s.rejected+1, sweeps=s.sweeps+count)
    return jax.lax.cond(good, lambda: new, lambda: retry)


@partial(jax.jit, static_argnames=("opt",))
def integrate(p, opt, start, stop, limit):
    """Advance to stop or return the last accepted state upon failure."""
    width = jnp.diff(p.grid.edge)
    shortest = jnp.min(jnp.where(p.grid.source > 0., width, jnp.inf))

    def step(current):
        s, retries = current
        rho, velocity, pressure, _ = gas.primitive_gas(p.grid, s.U).T
        wave = abs(velocity)+jnp.sqrt(GAMMA*pressure/rho)
        crossing = jnp.min(width/wave)
        mass, power, _ = forcing(p.history, s.time)
        speed = jnp.sqrt(2*power/jnp.maximum(mass, 1.e-30))
        wind = jnp.where(mass > 0., shortest/speed, jnp.inf)
        dt = jnp.minimum(opt.cfl*jnp.minimum(crossing, wind), s.cap)
        # Midpoint forcing integrates each linear piece exactly. Resolve
        # even a short burst whose endpoints both have zero luminosity.
        ages = p.history[0]
        end = stop
        if len(ages) > 1:
            next_knot = jnp.searchsorted(ages, s.time, side="right")
            event = jnp.where(next_knot < len(ages), ages[next_knot], stop)
            end = jnp.minimum(stop, event)
        dt = jnp.minimum(dt, opt.max_step)
        # Avoid an extra roundoff-sized step before an event. Such a
        # step would also shrink the adaptive cap for the next interval.
        left = end-s.time
        dt = jnp.where(left <= dt*(1+1.e-12), left, dt)
        new = trial(p, opt, s, dt)
        arrived = (dt == left) & (new.steps > s.steps)
        failures = jnp.where(new.steps > s.steps, 0, retries+1)
        return new._replace(time=jnp.where(arrived, end, new.time)), failures

    def more(current):
        s, retries = current
        moving = (s.cap > 0.) & (s.time+s.cap > s.time)
        count = s.steps+s.rejected-start.steps-start.rejected
        return (s.time < stop) & moving & (count < limit) & (retries < 64)

    return jax.lax.while_loop(more, step, (start, 0))[0]
