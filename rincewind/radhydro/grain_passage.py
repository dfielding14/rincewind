"""Thermal sputtering during isobaric capture by a cloud."""

import jax.numpy as jnp

from .. import dust
from . import capture, grain_budget, matter


def time_weights(energy, power, start, finish, limit=None):
    """Elapsed time at each table knot and total energy released.

    Contract the weights with a second rate sampled at the knots to
    integrate that rate along the path. Both the cooling power and the
    second rate are linear in specific energy within each interval.
    All energies here are per unit mass [erg/g], power is in erg/g/s
    and the optional residence time limit is in seconds.
    """
    width, lo, hi, dt, invalid = capture._intervals(energy, power, start, finish)
    length = jnp.where(width > 0., width, 1.)
    if limit is None:
        invalid |= ~jnp.isfinite(dt.sum(-1))
        t = jnp.where(invalid[..., None], 0., dt)
    else:
        left = jnp.asarray(limit)[..., None] - capture._prior(dt)
        t = jnp.where(invalid[..., None], 0., jnp.clip(left, 0., dt))
    # The power evolves exponentially while energy is linear in power.
    z = jnp.where(hi > 0., (hi-lo)*t/length, 0.)
    small = jnp.abs(z) < .001
    safe = jnp.where(small, 1., jnp.maximum(z, -700.))
    f = -jnp.expm1(-safe)
    if limit is None:
        loss = width
    else:
        integral = jnp.where(small, 1.-z*(.5-z*(1./6.-z/24.)), f/safe)
        loss = jnp.where(t == dt, width, jnp.minimum(width, t*hi*integral))
    centroid = jnp.where(small, .5+z*(1./12.-z**2/720.), 1./f-1./safe)
    a, b = energy[..., :-1], energy[..., 1:]
    top = jnp.minimum(b, jnp.asarray(start)[..., None])
    span = jnp.where(b > a, b-a, 1.)
    low = t*jnp.clip((b-top + centroid*loss)/span, 0., 1.)
    high = t*jnp.clip((top-a - centroid*loss)/span, 0., 1.)
    if limit is not None:
        # Near a stall nearly all the time belongs to the cool knot.
        # Recover the small hot weight from the integrated power.
        p0, p1 = power[..., :-1], power[..., 1:]
        weight = (loss-p0*t)/jnp.where(p1 > p0, p1-p0, 1.)
        high = jnp.where(z > 1., jnp.clip(weight, 0., t), high)
    weights = jnp.concatenate((low, jnp.zeros_like(low[..., :1])), axis=-1)
    weights = weights.at[..., 1:].add(high)
    return weights, jnp.where(invalid, 0., loss.sum(-1))


def exposure(model, temperature, nH, energy, power, start, finish, *, limit=None):
    """Time [s], energy released [erg/g] and lost grain radii [cm].

    The knots in temperature [K] form a common 1D grid. Supply nH
    [cm⁻³], specific energy [erg/g] and cooling power [erg/g/s] along
    this grid. Start and finish are specific energies, and limit is
    an optional finite residence time [s]. An unsupported or stalled
    complete path gives infinite time and zero release and erosion.
    Use model=None for graphite and silicate without a size distribution.
    """
    weights, released = time_weights(energy, power, start, finish, limit)
    length = (weights*nH) @ dust.sputtering(model, 1., temperature)
    time = weights.sum(-1)
    if limit is None:
        time = jnp.where((start != finish) & (time == 0.), jnp.inf, time)
    return time, released, length


def _returned(p, opt, s, available):
    """Radius loss for the same trajectory and composition as capture.fields."""
    _, active, first, last, energy, rate, _, _, nH = capture._mixture(p, opt, s, sputtering=True)
    grid = p.medium.capture
    goal = capture.goal(opt.medium.clouds.law, first, last)
    # Stop at the capture criterion or when the paid heat runs out.
    last = jnp.maximum(goal, first-jnp.maximum(available, 0.))
    # Specific power and density both scale with pressure. The pressure
    # cancels in the radius integral, except through line quenching.
    _, _, shift = exposure(p.medium.grains, 10.**grid.logT, nH, energy, rate, first, last)
    return jnp.where(active[..., None], shift, 0.)


def _sample(supplied, remaining, ratio, cycles, hot_mass):
    """Limit simultaneous passages to the cold and shared hot inventories."""
    queued = supplied/jnp.where(cycles > 0., cycles, 1.)
    paired = ratio*queued
    bound = jnp.where(paired > remaining, remaining/jnp.where(paired > 0., paired, 1.), 1.)
    bound = jnp.where(cycles > 0., bound, 0.)
    # Each stream has its own cooling time but shares a diffuse donor.
    shared = (bound*queued).sum(0)
    common = jnp.minimum(1., hot_mass/jnp.where(shared > 0., shared, 1.))
    return supplied*bound*common


def _pairs(supplied, remaining, ratio, cycles, hot_mass):
    """Sample each parent stream before partitioning its surviving donors."""
    cohorts = supplied.ndim == 3
    hot = supplied.sum(0) if cohorts else supplied
    cold = remaining.sum(0) if cohorts else remaining
    sampled = _sample(hot, cold, ratio, cycles, hot_mass)
    fraction = ratio*sampled/jnp.where(cold > 0., cold, 1.)
    if cohorts:
        # Each cohort samples the same fraction of its new hot material.
        # Reduce both samples if that cohort lacks enough resident gas.
        share = sampled/jnp.where(hot > 0., hot, 1.)
        sampled = supplied*share
        cap = remaining/jnp.where(ratio > 0., ratio, 1.)
        sampled = jnp.where(ratio > 0., jnp.minimum(sampled, cap), sampled)
    return sampled, jnp.minimum(ratio*sampled, remaining), fraction


def erode(p, opt, s, supplied, remaining, cost, hot, cold, after, *,
          duration, hot_mass, slip, protected):
    """Process the surviving mixed parcel, separately by donor and layer.

    Supplied and remaining are grams per stream and cell. For unequal
    capture these arrays and the extensive record after have a leading
    cohort axis. The cooling path and time limit belong to the parent.
    """
    cfg = opt.medium
    ratio = cfg.clouds.f_mix*jnp.sqrt(s.temperature_ratio)/cfg.clouds.f_cool
    if cfg.internal is not None and cfg.internal.capture:
        cost = cost-cfg.internal.capture_work(s, slip, 1.)
    paid = (1.-cfg.skin_heat)*cost + capture.eddy_heat(cfg, s)
    shift = _returned(p, opt, s, paid/(1.+ratio))
    sampled, cycled, fraction = _pairs(supplied, remaining, ratio, duration*s.inv_capture, hot_mass)
    donors = supplied, remaining, hot, cold, protected
    new, passage = sputter(p, opt, donors, sampled, cycled, after, shift)
    return new, passage, fraction


def sputter(p, opt, donors, sampled, cycled, after, shift):
    """Apply the paid exposure to both donors and return neutral atoms."""
    m, net, cfg = p.medium.grains, p.plasma, opt.medium
    supplied, remaining, hot, cold, protected = donors
    untouched = protected + (remaining-cycled)[..., None]*cold + (supplied-sampled)[..., None]*hot
    before = jnp.stack((sampled[..., None]*hot, cycled[..., None]*cold))
    # The last layer field holds gas enthalpy. Preserve it. Only change
    # the grain sizes and place the sputtered nuclei in neutral stages.
    ni = len(net.weight)
    x, grains = matter.unpack(net, matter.layers(before, cfg.layers)[..., :-1])
    atoms, solids = dust.erode(m, net, jnp.zeros_like(x), grains, shift[..., None, :])
    resident = matter.layers(untouched, cfg.layers)[..., ni:-1]
    new = matter.layers(after, cfg.layers).at[..., :ni].add(atoms.sum(0))
    new = new.at[..., ni:-1].set(resident+jnp.concatenate(solids, -1).sum(0))
    axes = tuple(range(1, grains.mass.ndim-1))
    exposed = grain_budget._materials(p, grains.mass.sum(axes))
    loss = grain_budget._materials(p, grains.mass-solids.mass)
    loss = jnp.maximum(loss, 0.).sum(axes)
    changed = (sampled > 0.) & jnp.any(shift > 0., -1)
    new = jnp.where(changed[..., None], new.reshape(after.shape), after)
    return new, jnp.stack((exposed, loss))
