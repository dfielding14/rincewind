"""Isobaric cooling of donor ions in the dark. See docs/parcel-cooling.md."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import cloud_ratios, dust
from ..radiation.atoms import K_B
from . import capture, charge, coupling, grain_passage, matter
from .capture import CP


class Exposure(NamedTuple):
    """Residence and collision integrals on the plasma temperature grid."""
    time: jax.Array     # s
    volume: jax.Array   # cm³ s/g
    number: jax.Array   # s/g, by selected charge stage
    pairs: jax.Array    # s/(g cm³), by selected charge stage


class Path(NamedTuple):
    ions: jax.Array       # gram equivalents per gram
    enthalpy: jax.Array   # specific thermal enthalpy [erg/g]
    time: jax.Array       # s
    emitted: jax.Array    # erg/g
    photons: jax.Array | None  # counts/g
    erosion: jax.Array | None  # lost grain radii [cm]
    exposure: Exposure | None = None

    def reached(self, goal):
        """Did the mixture reach the requested positive thermal enthalpy?"""
        # Fusing the endpoint arithmetic in a subsequent rate calculation
        # can round the same target differently from the cooling loop.
        eps = jnp.finfo(self.enthalpy.dtype).eps
        return self.enthalpy <= goal*(1.+8.*eps)


def _deposit(table, at, sample):
    """Split each integral with exactly the atomic interpolation weights."""
    i, w = at
    row = jnp.arange(len(i))

    def add(total, value):
        fraction = w if value.ndim == 1 else w[:, None]
        total = total.at[row, i].add((1.-fraction)*value)
        return total.at[row, i+1].add(fraction*value)

    return jax.tree.map(add, table, sample)


def _charges(x, up, down):
    """Positive second-order update and mean populations for given exposures."""
    # The explicit old-state weight tends to 1/2 for short steps.
    # Even for arbitrarily stiff rates the unspent fraction is 2*w.
    w = 1./(2.+up+down)
    old = w*x
    rhs = 2.*old + jnp.roll(up*old, 1, -1) + jnp.roll(down*old, -1, -1)
    z = charge.solve(rhs, (1.-w)*up, (1.-w)*down, jnp.zeros_like(x), 1.)
    return z, old+(1.-w)*z


def _trial(net, x, rho, at, D):
    """Advance by D = integral n_e dt [s/cm³] at the estimated midpoint."""
    n = x@net.electrons
    # In fully neutral gas use reference H nuclei for the exposure clock.
    collisions = jnp.where(n > 0., D, 0.)[:, None]
    z, mean = _charges(x, collisions*charge.linear(net.impact, at),
                       collisions*charge.linear(net.alpha, at))
    # Integrate 1/n_e for an electron population linear in exposure.
    m = z@net.electrons
    upper = jnp.maximum(jnp.maximum(n, m), 1.e-100)
    y = jnp.minimum(n, m)/upper
    slope = -jnp.log(jnp.maximum(y, 1.e-100))/jnp.maximum(1.-y, 1.e-8)
    ne = rho*upper/jnp.where(y > 1.-1.e-6, 1.+.5*(1.-y), slope)
    ne = jnp.where(n > 0., ne, 0.)
    dt = D/jnp.where(n > 0., ne, rho*net.nuclei[0])
    pairs = collisions*mean*net.weight
    loss = jnp.sum(pairs*charge.linear(net.power, at), -1)
    loss += (dt/rho)*coupling.neutral_loss(net, at, mean*net.weight*rho[:, None], ne)
    return z, dt, pairs, loss


@partial(jax.jit, static_argnames=("light", "stages"))
def follow(net, pressure, ions, start, stop, *, change=.06, light=True, grains=None, stages=()):
    """Dark collisional trajectories to a specified thermal enthalpy [erg/g].

    Pressure [erg/cm³], start and stop broadcast over the leading ion axes.
    Check the returned enthalpy for a stall, an exhausted step limit, or
    an endpoint beyond the rate table. Grains receive the exposure without
    changing the gas mixture during the path. No incident light, grain
    cooling or ion-neutral charge exchange is included.

    An optional tuple of indices into net.weight selects charge stages
    for the exposure integrals. Their final axes are temperature, then
    stage in the supplied order. Time and volume omit the stage axis.
    """
    shape = ions.shape[:-1]
    P, h, end = (jnp.broadcast_to(v, shape).ravel() for v in (pressure, start, stop))
    x = ions.reshape(len(h), -1)
    heat = CP*K_B*(net.weight+net.electrons)
    lo, hi = 10.**net.logT[0], 10.**net.logT[-1]
    zero = jnp.zeros_like(h)
    table = None
    if stages:
        if len(set(stages)) != len(stages) or min(stages) < 0 or max(stages) >= len(net.weight):
            raise ValueError("Select distinct charge indices in the plasma table")
        stage = jnp.asarray(stages)
        clock = jnp.zeros((len(x), len(net.logT)))
        by_ion = jnp.zeros((*clock.shape, len(stages)))
        table = Exposure(clock, clock, by_ion, by_ion)

    def advance(state):
        i, D, dH, dT, path = state
        x, h, t, emitted, photons, erosion, exposure = path
        T = h/(x@heat)
        Tmid = T*jnp.clip(1.+.5*dT*D, 1.-change, 1.+change)
        Hmid = h*jnp.clip(1.+.5*dH*D, 1.-change, 1.+change)
        at = charge.interval(net.logT, Tmid)
        rho = CP*P/Hmid
        z, dt, pairs, loss = _trial(net, x, rho, at, D)
        drop = loss+(z-x)@net.binding
        fh = -drop/h
        ft = (1.+fh)*(x@heat)/(z@heat)-1.
        size = jnp.maximum(abs(ft), abs(fh))
        # Resolve rapid changes in the electron supply and ionic stages.
        ne = jnp.maximum(1.e-4*(x@net.weight), x@net.electrons)
        size = jnp.maximum(size, .35*abs((z-x)@net.electrons)/ne)
        size = jnp.maximum(size, .3*jnp.max(abs(z-x)/jnp.maximum(1., x+z), -1))
        stalled = (size == 0.) & (loss == 0.)
        ok = (D > 0.) & (size <= 1.7*change) & ~stalled
        finish = h-drop <= end
        last = (h-end)/jnp.where(drop > 0., drop, 1.)
        w = jnp.where(ok, jnp.where(finish, last, 1.), 0.)
        H = jnp.where(ok & finish, end, h-w*drop)
        X = (1.-w[:, None])*x+w[:, None]*z
        inside = (H >= lo*(X@heat)) & (H <= hi*(X@heat))
        w = jnp.where(inside, w, 0.)
        if light:
            photons += charge.spectrum(net, at, w[:, None]*pairs)
        if grains is not None:
            nH = rho*net.nuclei[0]*x[:, :2].sum(-1)
            erosion += (w*dt)[:, None]*dust.sputtering(grains, nH, Tmid)
        if stages:
            elapsed = w*dt
            count = .5*(x[:, stage]+X[:, stage])*net.weight[stage]
            sample = Exposure(elapsed, elapsed/rho, elapsed[:, None]*count, w[:, None]*pairs[:, stage])
            exposure = _deposit(exposure, at, sample)
        step = Path(jnp.where(inside[:, None], X, x), jnp.where(inside, H, h),
                    t+w*dt, emitted+w*loss, photons, erosion, exposure)
        safe = jnp.where(D > 0., D, 1.)
        dH, dT = jnp.where(ok, fh/safe, dH), jnp.where(ok, ft/safe, dT)
        D *= jnp.clip(change/jnp.maximum(size, 1.e-12), .1, 2.)
        live = inside & (H > end) & ~stalled & (D < 1.e30)
        return i+1, jnp.where(live, D, 0.), dH, dT, step

    T = h/(x@heat)
    at = charge.interval(net.logT, T)
    rate = jnp.max(charge.linear(net.impact+net.alpha, at), -1)
    power = jnp.sum(x*net.weight*charge.linear(net.power, at), -1)
    live = (h > end) & (T >= lo) & (T <= hi)
    D = change/jnp.maximum(jnp.maximum(rate, power/h), 1.e-20)
    q = jnp.zeros((len(h), len(net.photon))) if light else None
    r = jnp.zeros_like(dust.sputtering(grains, 1., T)) if grains is not None else None
    initial = (0, jnp.where(live, D, 0.), zero, zero, Path(x, h, zero, zero, q, r, table))

    def more(state):
        return (state[0]*change < 20.) & jnp.any(state[1] > 0.)

    path = jax.lax.while_loop(more, advance, initial)[-1]
    return jax.tree.map(lambda a: a.reshape(shape+a.shape[1:]), path)


def rate(p, opt, s):
    """Inverse time to release the required fraction of excess thermal enthalpy."""
    model, net = opt.medium, p.plasma
    if not model.capture_lines:
        net = net._replace(fine_structure=None)
    ni = len(net.weight)
    hot = matter.layers(s.passive_hot, model.layers)[..., :ni].sum(-2)
    cold = matter.feed(s.passive_cold, model.layers, model.exchange_depth, ni)
    blend = cloud_ratios.blends(s, model.clouds)
    f = blend.hot
    ions = f[..., None]*hot+(1.-f[..., None])*cold
    end = CP*s.temperature
    paid = CP*(s.pressure/s.rho-s.temperature)+.5*s.slip**2
    if model.internal is not None and model.internal.capture:
        paid -= model.internal.capture_work(s, s.slip, 1.)
    start = end+jnp.where(s.active, f*(paid+capture.eddy_heat(model, s)), 0.)
    goal = capture.goal(model.clouds.law, start, end)
    path = follow(net, blend.pressure, ions, start, goal, change=model.capture_nei, light=False)
    hit = s.active & path.reached(goal) & (path.time > 0.)
    return jnp.where(hit, 1./jnp.where(hit, path.time, 1.), 0.)


def _light(p, opt, s, paid, stirring, spent, emitted):
    """Use each blend's own equilibrium spectrum for its unsampled heat."""
    law = opt.medium.clouds.law
    if law.n_paths == 1:
        cie, _ = capture.spectrum(p, opt, s)
        photons = emitted+jnp.maximum(0., paid-spent)[..., None]*cie
        if stirring is not None:
            photons = jnp.stack((photons, stirring[..., None]*cie))
        return photons
    shares = law.shares(s)
    spare = jnp.maximum(0., paid*shares-spent)
    if stirring is None:
        photons, _ = capture.combine(p, opt, s, spare)
        return photons+emitted.sum(0)
    budgets = jnp.stack((spare, stirring*shares), axis=1)
    photons, _ = capture.combine(p, opt, s, budgets)
    return photons.at[0].add(emitted.sum(0))


def process(p, opt, s, book, cold, donors, duration, hot_mass):
    """React surviving donor pairs using the actual heat paid in this substep."""
    net, model = p.plasma, opt.medium
    if not model.capture_lines:
        net = net._replace(fine_structure=None)
    ni = len(net.weight)
    supplied, remaining, incoming, resident, protected = donors
    blend = cloud_ratios.blends(s, model.clouds)
    ratio = (1.-blend.hot)/blend.hot
    supplied = jnp.where(cold[..., 0] > 0., supplied, 0.)
    cycles = duration*s.inv_capture
    law = model.clouds.law
    if law.n_paths > 1:
        hot, cycled, peak = grain_passage._path_pairs(
            supplied, remaining, ratio, cycles, hot_mass, law.shares(s))
    else:
        hot, cycled, peak = grain_passage._pairs(supplied, remaining, ratio, cycles, hot_mass)

    def collect(x):
        return x.sum(0) if law.n_paths > 1 else x

    hot = jnp.where(ratio > 0., cycled/jnp.where(ratio > 0., ratio, 1.), hot)
    mass = (1.+ratio)*hot
    pair = incoming+ratio[..., None]*resident
    x = matter.layers(pair, model.layers)[..., :ni]/(1.+ratio[..., None, None])
    initial = x.sum(-2)
    empty = (net.electrons == 0.).astype(float)
    initial = jnp.where(mass[..., None] > 0., initial, empty)
    reserve = 0. if book.stirring is None else book.stirring
    paid = book.radiation-reserve
    full = book.grow*(1.+ratio)
    end = CP*s.temperature
    start = end+jnp.where(mass > 0., paid/jnp.where(full > 0., full, 1.), 0.)
    grains = p.medium.grains if model.capture_dust else None
    path = follow(net, blend.pressure, initial, start, end, change=model.capture_nei, grains=grains)
    hit = path.reached(capture.goal(law, start, end))
    mass = jnp.where(hit, mass, 0.)
    after = matter.layers(cold[..., 5:], model.layers)
    old = mass[..., None, None]*x
    if law.n_paths > 1:
        # Keep roundoff in shared donors from producing negative ions.
        total = collect(old)
        old *= jnp.minimum(1., after[..., :ni]/jnp.where(total > 0., total, 1.))
    else:
        old = jnp.minimum(old, after[..., :ni])
    # Preserve each layer's inventory of each element, including depletion.
    a = path.ions@net.members
    y = path.ions/jnp.where(a > 0., a, 1.)[..., net.element]
    new = (old@net.members)[..., net.element]*y[..., None, :]
    binding = collect((new-old).sum(-2))@net.binding
    ions = jnp.maximum(0., after[..., :ni]-collect(old))+collect(new)
    record = after.at[..., :ni].set(ions).reshape(cold[..., 5:].shape)
    passage = None
    if grains is not None:
        hot = mass/(1.+ratio)
        record, passage = grain_passage.sputter(p, opt, donors, hot, ratio*hot, record, path.erosion)
    # Material stripped in the same step or lacking a partner cannot
    # donate ions. Keep the equilibrium spectrum for its mechanical loss.
    photons = _light(p, opt, s, paid, book.stirring,
                     mass*(start-path.enthalpy), mass[..., None]*path.photons)
    missed = jnp.maximum(book.grow-collect(mass/(1.+ratio)), 0.)
    book = book._replace(radiation=book.radiation-binding, photons=photons,
                         capture_unsampled=missed, passage=passage)
    return cold.at[..., 5:].set(record), book, jnp.max(peak)
