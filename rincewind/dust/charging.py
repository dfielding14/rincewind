"""Selective carbon accretion on cold graphite. All kernel inputs are cgs."""

from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates
import numpy as np

from ..radiation.atoms import EV, K_B
from . import encounters
from .change import _deposit
from .sizes import surface, translate

_M_E = 9.1093837e-28


class Charging(NamedTuple):
    stages: np.ndarray           # C and C+ indices
    cohorts: np.ndarray          # graphite grain indices
    neutral: float               # retention probability for neutral C
    ion: float                   # retention probability for C+
    return_neutral: float        # fraction of unretained C+ returned as neutral C
    hydrogen: float              # fraction of proton impacts returned as neutral H
    gas_heat: float              # fraction of recombination energy heating the gas
    photo: np.ndarray            # photoelectrons per incident photon times cm²/g
    rates: np.ndarray            # log of mean C+ collision enhancement


def charged(model, net, *, neutral, ion, return_neutral=0., hydrogen=0., gas_heat=0.):
    """Enable charge-selective carbon uptake by graphite at T <= 300 K.

    Supply retention probabilities for neutral and singly ionized carbon.
    return_neutral is the chance that an unretained C+ leaves as C.
    hydrogen is the chance that a proton leaves as H. In an implicit
    wind, gas_heat sets the share of their recombination energy heating
    gas directly. The balance goes to grains. See docs/grain-charge.md
    for assumptions about photoemission, small grains and ion charge.
    """
    stages = np.flatnonzero(np.bincount(net.element)[net.element] == 7)
    cohorts = np.flatnonzero(model.material == 0)
    if stages.size != 7 or cohorts.size == 0:
        raise ValueError("Charge-selective growth needs carbon and graphite")
    if not all(0. <= x <= 1. for x in (neutral, ion, return_neutral, hydrogen, gas_heat)):
        raise ValueError("Supply probabilities between zero and one")
    optics = model.optics
    photo = optics.absorption[:, 0]*encounters.photo_yield(optics.size, net.photon/EV)
    cfg = Charging(stages[:2], cohorts, neutral, ion, return_neutral, hydrogen, gas_heat,
                   photo, encounters.table())
    return model._replace(charging=cfg)


def _ratio(x, y):
    return x/jnp.where(y > 0., y, 1.)


def _focus(model, radius, T, electrons, current, flux):
    # Evaluate the neutral-grain photoelectron rate per gram by log-radius
    # interpolation. Multiplication by mass/area gives the incident current.
    c = model.charging
    grid = model.optics.size
    a = jnp.maximum(radius, 1.e-7)
    light = jnp.broadcast_to(flux, (*a.shape[:-1], model.photon.size)) @ c.photo.T
    if grid.size > 1:
        hi = jnp.clip(jnp.searchsorted(grid, a), 1, grid.size-1)
        r = jnp.asarray(grid)
        w = jnp.clip(jnp.log(a/r[hi-1])/jnp.log(r[hi]/r[hi-1]), 0., 1.)
        light = ((1.-w)*jnp.take_along_axis(light, hi-1, -1)
                 + w*jnp.take_along_axis(light, hi, -1))
    rho = jnp.asarray(model.density)[c.cohorts]
    if model.area_optics is not None:
        rho = rho[0]  # graphite density at any sampling radius
    photo = light*(4./3.)*rho*a
    stick = -.5*jnp.expm1(-a/1.e-7)
    e = electrons[..., None]*stick
    tau = a*(K_B/(14.4e-8*EV))*T[..., None]
    ion = _ratio(current[..., None], e)
    gamma = _ratio(photo, e*jnp.sqrt(8.*K_B*T[..., None]/(jnp.pi*_M_E)))
    coords = (tau, ion, 1. + 100.*gamma*tau/(1.+tau))
    point = [(jnp.log(jnp.clip(x, np.exp(lo), np.exp(hi))) - lo)*(n-1)/(hi-lo)
             for x, lo, hi, n in zip(coords, encounters.LOW, encounters.HIGH, encounters.SHAPE)]
    enhancement = jnp.exp(map_coordinates(jnp.asarray(c.rates), point, order=1, mode="nearest"))
    # With no free charges, assume neutral grains in the dark. Without a
    # compensating electron current, light completely suppresses ion capture.
    empty = jnp.where(photo > 0., 0., 1.+jnp.sqrt(jnp.pi/(2.*tau)))
    return jnp.where(e > 0., enhancement, empty)


def _focused_area(model, state, T, electrons, current, flux):
    """Ion collision area [cm²]. Use the same enhancement at shared edges."""
    from .area_optics import _weights

    slot = model.charging.cohorts
    n = state.number[..., slot]
    s = state.area[..., slot]/jnp.pi
    v = (.75/jnp.pi)*state.mass[..., slot]/jnp.asarray(model.density)[slot]
    edge = jnp.asarray(model.edges[1:-1])
    lo, hi = edge[:-1], edge[1:]
    mid = jnp.sqrt(lo*hi)

    # The outer bins each have one shared edge b. Match all three
    # moments with grains there and at a second radius a. Adding grains
    # at b leaves both a and the area of the grains at a unchanged.
    ends = jnp.array([0, -1])
    b = edge[ends]
    square = s[..., ends]
    ds = square-b*b*n[..., ends]
    dv = v[..., ends]-b*square
    # Here dv/ds = a²/(a+b). If all grains sit at b, ds = dv = 0.
    dv = jnp.where(ds != 0., dv, 0.)
    x = jnp.maximum(0., dv/jnp.where(ds != 0., ds, 1.))
    a = .5*(x+jnp.sqrt(x*(x+4.*b)))
    other = jnp.clip(dv/jnp.where(a != b, a-b, 1.), 0., square)

    # Evaluate focusing once at each edge, each interior midpoint and
    # the two moving radii. All graphite has the same material density.
    radii = jnp.concatenate((jnp.broadcast_to(edge, s[..., 1:].shape),
                             jnp.broadcast_to(mid, s[..., 1:-1].shape), a), axis=-1)
    f = _focus(model, radii, T, electrons, current, flux)
    central, terminal = f[..., len(edge):-2], f[..., -2:]
    f = f[..., :len(edge)]
    outer = (square-other)*f[..., ends]+other*terminal

    # In the interior bins, interpolate a² f(a) in the same positive
    # basis as the optical cross-sections.
    cross = edge**2*f
    left, right = cross[..., :-1], cross[..., 1:]
    u, w, z = jnp.moveaxis(_weights(lo, hi, 1., mid**2, mid**3), -1, 0)
    center = jnp.maximum(0., _ratio(mid**2*central-u*left-z*right, w))
    weight = _weights(lo, hi, n[..., 1:-1], s[..., 1:-1], v[..., 1:-1])
    inside = (weight*jnp.stack((left, center, right), axis=-1)).sum(-1)
    total = jnp.concatenate((outer[..., :1], inside, outer[..., 1:]), axis=-1)
    return jnp.pi*jnp.where(state.mass[..., slot] > 0., total, 0.)


def impacts(model, net, ions, state, nH, T, flux):
    """Return C and C+ impact rates [s⁻¹ per atom in gas, by graphite cohort].

    Hold the charge distribution in equilibrium at the local spectral
    photon flux [photons cm⁻² s⁻¹ per group]. Pass zeros for dark gas.
    The returned rates exclude the probability of sticking. This
    approximation is restricted to temperatures from 0 to 300 K.
    """
    c = model.charging
    r, A = surface(model, state)
    r, A = r[..., c.cohorts], A[..., c.cohorts]
    H = (ions @ net.members[:, 0])*net.nuclei[0]
    T = jnp.asarray(T)
    valid = (T > 0.) & (T <= 300.) & (H > 0.)
    T = jnp.where(valid, T, 1.)
    inverse = jnp.where(valid, _ratio(nH, H), 0.)
    mass = jnp.asarray(model.atomic_mass)[net.element]
    electrons = (ions @ net.electrons)*inverse
    current = (ions @ (net.electrons*jnp.sqrt(_M_E/mass)))*inverse
    speed = jnp.sqrt((8.*K_B/jnp.pi)*T/mass[c.stages[0]])
    rate = A*(speed*inverse)[..., None]
    if model.area_optics is not None:
        area = _focused_area(model, state, T, electrons, current, flux)
        return rate, area*(speed*inverse)[..., None]
    focus = _focus(model, r, T, electrons, current, flux)
    return rate, rate*focus


def _retention(neutral, ion, x, y, keep):
    """C⁰ lost, C⁺ lost and C⁰ deposited for constant rates times dt, x and y."""
    consumed = neutral*(-jnp.expm1(-x))
    removed = ion*(-jnp.expm1(-y))
    back = (1.-keep)*removed
    # Some returned atoms can themselves stick before the step ends.
    d = abs(x-y)
    f = jnp.where(d > 0., _ratio(-jnp.expm1(-d), d), 1.)
    left = (1.-keep)*ion*(y*jnp.exp(-jnp.minimum(x, y))*f)
    left = jnp.where(x == 0., back, jnp.minimum(left, back))
    return consumed-left, removed, consumed+(back-left)


class Reactions(NamedTuple):
    down: jnp.ndarray     # recombination rates by ion stage [1/s]
    sink: jnp.ndarray     # deposition rates by ion stage [1/s]
    neutral: jnp.ndarray  # neutral carbon deposition rates by size [1/s]
    ion: jnp.ndarray      # C+ deposition rates by size [1/s]


def deposit(model, net, ions, state, dt, rates):
    """Credit graphite with the atoms consumed in an implicit gas solve."""
    c = model.charging
    i, j = c.stages
    gain = ions[..., i, None]*rates.neutral + ions[..., j, None]*rates.ion
    mass = dt*net.weight[i]*model.atomic_mass[net.element[i]]*gain
    if model.edges is None:
        return state._replace(mass=state.mass.at[..., c.cohorts].add(mass))
    shift = jnp.zeros_like(state.mass).at[..., c.cohorts].set(_deposit(model, state, mass))
    return translate(model, state, shift)


def capture(model, net, ions, state, dt, nH, T, cold, flux, defer):
    """Ion loss [gram equivalents], carbon deposit [g], deferred rates [1/s]."""
    c = model.charging
    neutral, ion = impacts(model, net, ions, state, nH, T, flux)
    a, b = neutral.sum(-1), ion.sum(-1)
    i, j = c.stages
    mass = model.atomic_mass[net.element[i]]
    hrate = cold*b*c.hydrogen*jnp.sqrt(mass/model.atomic_mass[0])
    back = (1.-c.ion)*c.return_neutral
    loss = jnp.zeros_like(ions)
    if defer:
        # Let deposition compete with gas reactions in the same solve.
        down = loss.at[..., 1].set(hrate).at[..., j].set(cold*b*back)
        k0 = neutral*(jnp.asarray(cold)*c.neutral)[..., None]
        k1 = ion*(jnp.asarray(cold)*c.ion)[..., None]
        sink = loss.at[..., i].set(k0.sum(-1)).at[..., j].set(k1.sum(-1))
        return loss, None, Reactions(down, sink, k0, k1)

    h = ions[..., 1]*(-jnp.expm1(-dt*hrate))
    loss = loss.at[..., 0].set(-h).at[..., 1].set(h)
    remove = c.ion + back
    keep = _ratio(c.ion, remove)
    x = dt*cold*c.neutral*a
    y = dt*cold*remove*b
    lost, plus, atoms = _retention(ions[..., i], ions[..., j], x, y, keep)
    gain = _ratio(atoms, a)[..., None]*neutral + _ratio(keep*plus, b)[..., None]*ion
    loss = loss.at[..., i].set(lost).at[..., j].set(plus)
    return loss, (net.weight[i]*mass)*gain, None
