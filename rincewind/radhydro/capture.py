"""Optically thin, isobaric cooling of mixed material before escape.

At fixed abundances and in the low-density limit, the elapsed time is
inversely proportional to pressure. Tabulate the thermodynamics in
collisional equilibrium, keeping elemental abundances as linear factors.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import charge, matter

CP = GAMMA/(GAMMA-1.)


def enabled(law):
    """Does the cloud law require a cooling trajectory?"""
    return getattr(law, "cooling_path", False) or getattr(law, "partial_cooling", False)


class Curve(NamedTuple):
    logT: jax.Array
    theta: jax.Array      # P/rho [erg/g] by temperature and element
    binding: jax.Array    # stored ionization energy [erg/g]
    electrons: jax.Array  # free electrons per gram
    power: jax.Array      # radiated erg cm³/g/s per electron
    neutral: jax.Array    # neutral excitation power divided by rho²


@jax.jit
def _curve(net, knots):
    T = 10.**knots
    at = charge.interval(net.logT, T)
    zero = jnp.zeros((len(T), len(net.weight)))
    initial = zero+(net.electrons == 0.)
    x = charge.advance(net, initial, jnp.ones_like(T), at, (zero, zero), charge.STEADY)
    N = x*net.weight
    electrons = (x*net.electrons) @ net.members
    theta = K_B*T[:, None]*(N @ net.members + electrons)
    binding = (x*net.binding) @ net.members
    power = (N*charge.linear(net.power, at)) @ net.members
    neutral = jnp.zeros_like(power)
    if net.neutral_lines is not None:
        partner, target, table = net.neutral_lines
        pairs = N[:, partner]*N[:, target]
        neutral = (pairs*charge.linear(table, at)) @ net.members[target]
    return Curve(knots, theta, binding, electrons, power, neutral)


def table(net, curve=None):
    """Resolve recombination transitions between the supplied rate knots."""
    knots = np.asarray(net.logT)
    if curve is not None:
        extra = np.asarray(curve[0])
        knots = np.union1d(knots, extra[(knots[0] < extra) & (extra < knots[-1])])
    count = np.maximum(1, np.ceil(100*np.diff(knots)).astype(int))
    index = np.r_[0, np.cumsum(count)]
    grid = np.interp(np.arange(index[-1]+1), index, knots)
    return _curve(net, grid)


def _elapsed(width, left, right):
    """Piecewise linear loss gives elapsed time = ΔE / logarithmic mean loss."""
    lo, hi = jnp.minimum(left, right), jnp.maximum(left, right)
    ratio = lo/jnp.where(hi > 0., hi, 1.)
    logratio = -jnp.log(jnp.maximum(ratio, 1.e-300))
    weight = jnp.where(ratio > 1.-1.e-6, 1.+.5*(1.-ratio),
                       logratio/jnp.maximum(1.-ratio, 1.e-6))
    dt = width*weight/jnp.where(hi > 0., hi, 1.)
    return jnp.where((width > 0.) & (lo <= 0.), jnp.inf, dt)


def path(energy, rate, first, last, escape=None, deterministic=False):
    """Elapsed time and expected fraction of energy emitted before escape.

    Both tables run in increasing energy along their last axis. An
    intervening zero of the loss stalls cooling. The integral starts at
    the *high* energy end of each interval. No rates are extrapolated.
    """
    a, b = energy[..., :-1], energy[..., 1:]
    start = jnp.maximum(a, last[..., None])
    stop = jnp.minimum(b, first[..., None])
    width = jnp.maximum(0., stop-start)

    def sample(x):
        w = jnp.clip((x-a)/jnp.where(b > a, b-a, 1.), 0., 1.)
        return (1.-w)*rate[..., :-1]+w*rate[..., 1:]

    left, right = sample(start), sample(stop)
    dt = _elapsed(width, left, right)
    invalid = (jnp.any(b < a, -1) | (first > energy[..., -1]) |
               (last < energy[..., 0]) | (last > energy[..., -1]))
    elapsed = jnp.where(invalid, jnp.inf, dt.sum(-1))
    if escape is None:
        return elapsed, None

    prior = jnp.cumsum(dt[..., :0:-1], axis=-1)[..., ::-1]
    prior = jnp.concatenate((prior, jnp.zeros_like(dt[..., :1])), axis=-1)

    def surviving(f):
        time = prior + _elapsed(f*width, right, (1.-f)*right+f*left)
        stalled = jnp.isinf(time)
        age = escape[..., None]*jnp.where(stalled, 0., time)
        weight = jnp.exp(-age) if deterministic else 1./(1.+age)
        return jnp.where(stalled, 0., weight)

    # Two-point Gauss rule in released energy, including intervals
    # that cool partway but never cross a zero of the loss.
    offset = .5/np.sqrt(3.)
    mean = .5*(surviving(.5-offset)+surviving(.5+offset))
    lost = (width*mean).sum(-1)
    release = jnp.where(first > last, lost/jnp.maximum(first-last, 1.e-30), 1.)
    return elapsed, jnp.where(invalid, 0., jnp.clip(release, 0., 1.))


def fields(p, opt, s):
    """Time to reach the cloud kinetic temperature and optional escaped heat."""
    net, model, grid = p.plasma, opt.medium, p.medium.capture
    ni = len(net.weight)
    hot = matter.layers(s.passive_hot, model.layers)[..., :ni].sum(-2)
    cold = matter.feed(s.passive_cold, model.layers, model.exchange_depth, ni)
    cold = jnp.where(s.present[..., None], cold, hot)
    T = s.temperature/(K_B*(cold @ (net.weight+net.electrons)))
    # Use the same hot and cold feed rates as MixingParcel.
    clouds = model.clouds
    norm = clouds.f_cool + clouds.f_mix*jnp.sqrt(s.temperature_ratio)
    f = clouds.f_cool/jnp.where(norm > 0., norm, 1.)
    mixed = f[..., None]*hot + (1.-f[..., None])*cold
    first = CP*(f*(s.pressure/s.rho)+(1.-f)*s.temperature)
    first += .5*model.slip_heat*f*(1.-f)*s.slip**2
    if opt.mode == "nei":
        first += mixed @ net.binding

    def sum_elements(values):
        if p.medium.grains is None:
            return jnp.sum(values, -1)
        return (mixed @ net.members) @ values.T

    theta = sum_elements(grid.theta)
    energy = CP*theta
    if opt.mode == "nei":
        energy += sum_elements(grid.binding)
    loss = sum_elements(grid.power)*sum_elements(grid.electrons) + sum_elements(grid.neutral)
    if p.curve is not None:
        loss = net.nuclei[0]**2*jnp.interp(grid.logT, *p.curve, left=0.)
    # Specific radiated power is rho * loss = P * loss / theta.
    i, w = charge.interval(grid.logT, T)
    if p.medium.grains is None:
        last = (1.-w)*energy[i]+w*energy[i+1]
    else:
        e = jnp.take_along_axis(energy, jnp.stack((i, i+1), -1), axis=-1)
        last = (1.-w)*e[..., 0]+w*e[..., 1]
    law = clouds.law
    escape = None
    if getattr(law, "partial_cooling", False):
        escape = law.escape_rate(s, clouds)/s.pressure
    elapsed, release = path(energy, loss/theta, first, last, escape,
                            getattr(law, "deterministic", False))
    supported = s.active & (T >= 10.**grid.logT[0]*(1.-1.e-12))
    supported &= T <= 10.**grid.logT[-1]*(1.+1.e-12)
    rates = dict(inv_capture=jnp.where(supported, s.pressure/jnp.maximum(elapsed, 1.e-30), 0.))
    if release is not None:
        rates["release"] = jnp.where(supported, release, 0.)
    return rates
