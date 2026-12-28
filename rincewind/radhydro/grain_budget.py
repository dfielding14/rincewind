"""Domain-integrated solid mass [g] by phase and material."""

import jax.numpy as jnp


ENTRIES = ("initial", "injected", "inner_inflow", "outer_inflow",
           "inner_outflow", "outer_outflow", "received", "accreted", "eroded")
PASSAGE = ("capture_processed", "capture_eroded")
PAIRS = ("coagulated", "ejected", "unresolved")


def _materials(p, mass):
    """Sum size bins into graphite and silicate, including absent materials."""
    return mass @ (p.medium.grains.material[:, None] == jnp.arange(2))


def _solid(p, record):
    i, n = len(p.plasma.weight), len(p.medium.grains.size)
    return record[..., i:i+n]


def layers(p, passive):
    """Solid content of one or more packed layer records, including enthalpy."""
    grains = p.medium.grains
    width = len(p.plasma.weight) + len(grains.state_type._fields)*len(grains.size) + 1
    rows = passive.reshape(*passive.shape[:-1], passive.shape[-1]//width, width)
    return _materials(p, _solid(p, rows).sum(-2))


def inventory(p, extra):
    hot = _materials(p, extra.grains[:, :len(p.medium.grains.size)].sum(0))
    cold = layers(p, extra.cold[..., 5:]).sum((0, 1))
    return jnp.stack((hot, cold))


def transport(p, source, flux):
    """Diffuse injection, inward and outward mass rates at both boundaries."""
    mass = _solid(p, source).sum(0)
    faces = _solid(p, jnp.stack((-flux[0], flux[-1])))
    inward = jnp.maximum(-faces, 0.)
    outward = jnp.maximum(faces, 0.)
    return _materials(p, jnp.vstack((mass, inward, outward)))


def record(extra, *, phase=slice(None), **values):
    budget = extra.dust_budget
    for key, value in values.items():
        budget = budget.at[(ENTRIES+PASSAGE+PAIRS).index(key), phase].add(value)
    return extra._replace(dust_budget=budget)


def react(p, extra, before, after):
    """Separate growth from erosion after summing redistribution among sizes."""
    change = _materials(p, _solid(p, after)-_solid(p, before))

    def gain(x):
        mass = jnp.maximum(x, 0.).sum(0)
        return jnp.stack((mass[0], mass[1:].sum(0)))

    return record(extra, accreted=gain(change), eroded=gain(-change))


def transfers(budget):
    """Include the totals and the contribution of each boundary."""
    t = dict(zip(ENTRIES+PASSAGE+PAIRS, budget))
    if t:
        for flow in ("inflow", "outflow"):
            t[flow] = t["inner_"+flow]+t["outer_"+flow]
    return t


def residual(p, extra):
    t = transfers(extra.dust_budget)
    gain = t["initial"]+t["injected"]+t["inflow"]+t["received"]+t["accreted"]
    loss = t["outflow"]+t["received"][::-1]+t["eroded"]
    return inventory(p, extra) + loss - gain
