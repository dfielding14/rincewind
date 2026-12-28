"""Geometric grain collisions within one gas phase. See docs/grain-collisions.md."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import K_B
from . import grain_area
from .drift import stopping_time
from .model import radius


@dataclass(frozen=True)
class Collisions:
    """Compact grain encounters. Cutoff is the smallest surviving product [cm].

    Drag multiplies the gas drag coefficient for turbulent motions.
    Sticking and shattering are probabilities conditional on impact speed.
    Plasma adds Coulomb drag with photo_yield scaling photoelectron emission.
    """

    cutoff: float = 1.e-7
    drag: float = 1.
    sticking: float = 1.
    shattering: float = 1.
    plasma: bool = False
    photo_yield: float = 1.

    def __post_init__(self):
        if not (0. < self.cutoff < np.inf and 0. < self.drag < np.inf):
            raise ValueError("Grain cutoff and drag must be positive and finite")
        if not (0. <= self.sticking <= 1. and 0. <= self.shattering <= 1.):
            raise ValueError("Grain collision probabilities must be between zero and one")
        if self.plasma not in (False, True) or not 0. <= self.photo_yield < np.inf:
            raise ValueError("Check plasma drag and the photoelectron yield multiplier")


class Processing(NamedTuple):
    """Mass [g] by donor cohort and largest requested donor fraction per phase."""

    coagulated: jax.Array   # smaller partners, counted once per event
    ejected: jax.Array      # mass in the fragment spectrum before the cutoff
    unresolved: jax.Array  # fragments and remnants below the cutoff
    change: jax.Array


def _ratio(x, y):
    return x/jnp.where(y > 0., y, 1.)


def _cascade(x, y):
    """Pair variance / gas variance for Stokes numbers x and y."""
    b = jnp.minimum(1., 1.6*jnp.maximum(x, y))
    fast = 2.*b**2*(_ratio(x, b+x)+_ratio(y, b+y))
    slow = (x-y)**2/((1.+x)*(1.+y))
    return _ratio(fast+slow, x+y)


def stokes(model, state, sigma, length, T, nH, nHe, ne, *, drag=1., nH2=0., plasma=None):
    """Stopping time / eddy time, allowing for Gaussian slip.

    Supply the 1D dispersion [cm/s], driving scale [cm], temperature [K]
    and number densities [cm⁻³]. nH excludes hydrogen in molecules.
    Pass plasma_drag.coefficients(...) as plasma to include Coulomb drag.
    """
    a = radius(model, state)
    sigma, length, T, nH, nHe, ne, nH2 = [
        jnp.asarray(v)[..., None] for v in (sigma, length, T, nH, nHe, ne, nH2)]
    V = np.sqrt(3.)*sigma

    def response(w):
        t = stopping_time(a, model.density, nH, T, w, nHe=nHe, ne=ne, nH2=nH2)
        if plasma is not None:
            t /= 1.+t*plasma.rate(w)
        return _ratio(V, length*drag)*jnp.where(jnp.isfinite(t), t, 0.)

    def update(_, s):
        w = V*jnp.sqrt((128./(27.*np.pi))*_cascade(s, 0.))
        return .25*s+.75*response(w)

    return jax.lax.fori_loop(0, 10, update, response(0.))


def _thresholds(model, a):
    """Sticking and breakup speeds [cm/s], critical energy per mass [erg/g]."""
    graphite = model.material == 0
    gamma = jnp.where(graphite, 12., 25.)
    compliance = jnp.where(graphite, (1.-.50**2)/3.4e10, (1.-.17**2)/5.4e11)
    critical = jnp.where(graphite, 4.e10, 3.e11)/(2.*model.density)
    breakup = jnp.where(graphite, 1.2e5, 2.7e5)
    sum_a = a[:, None]+a
    reduced = a[:, None]*a/sum_a
    factor = 21.4*(2.*compliance)**(1./3.)/jnp.sqrt(model.density)
    stick = factor*(gamma/reduced)**(5./6.)*jnp.sqrt(1.-3.*reduced/sum_a)
    same = model.material[:, None] == model.material
    return jnp.where(same, jnp.minimum(stick, breakup), 0.), breakup, critical


def _contacts(model, a, m, count, volume, T, sigma, st, dt, cross=None):
    """Integrate the Maxwellian impact flux on either side of each threshold."""
    stick, breakup, Q = _thresholds(model, a)
    variance = K_B*T*(1./m[:, None]+1./m)
    if sigma is not None:
        variance += sigma**2*_cascade(st[:, None], st)
    c2 = 2.*variance
    pairs = count[:, None]*_ratio(count, volume)*np.pi
    pairs *= (a[:, None]+a)**2 if cross is None else cross
    contacts = dt*pairs*jnp.sqrt((4./np.pi)*c2)
    r = _ratio(stick**2, c2)
    slow = contacts*jnp.maximum(0., -jnp.expm1(-r)-r*jnp.exp(-r))

    # Two Gauss–Laguerre nodes in (v²-v_break²)/c² for each target.
    x = jnp.array([2.-np.sqrt(2.), 2.+np.sqrt(2.)])[:, None, None]
    t = _ratio(breakup[:, None]**2, c2)
    fast = contacts*jnp.exp(-t)*(t+x)*(1.-.25*x)
    energy = .5*(breakup[:, None]**2+c2*x)*m/(m[:, None]+m)
    return slow, fast, energy/(Q[:, None]+energy)


def _bin(model, cube):
    """Receiving cohort for each [target, projectile] product of volume ∝ a³."""
    k = model.edges.size-1
    first = jnp.arange(model.size.size)//k*k
    return first[:, None]+jnp.searchsorted(model.edges[1:-1]**3, cube)


def _add(model, index, values):
    return jnp.zeros_like(model.size).at[index].add(values)


def _product_area(model, dest, cube, number, shape, cutoff, largest):
    """Keep the relative spread in size, within the bounds of the new bin."""
    k = len(model.edges)-1
    j = dest % k
    lo = jnp.maximum(cutoff, jnp.asarray(model.edges)[j])
    hi = jnp.where(j == k-1, largest, jnp.asarray(model.size)[dest])
    # At fixed mean a³, the endpoints minimize area and a point maximizes it.
    low = lo**2 + (cube-lo**3)*(lo+hi)/(lo**2+lo*hi+hi**2)
    high = jnp.cbrt(cube)**2
    square = jnp.clip(shape*high, low, high)
    return _add(model, dest, np.pi*number*square)


def _fragments(model, top, eject, cutoff):
    """Integrate dn/da ∝ a⁻³·³ from 0.01 a_max to a_max over surviving bins.

    top and cutoff are cubed radii. Only the two end bins need individual
    integrals. Sum weights of full intervals by a reverse cumulative sum.
    """
    k = model.edges.size-1
    p = .7/3.
    hi = jnp.maximum(top, cutoff)
    lo = jnp.maximum(1.e-6*hi, cutoff)
    left, right = _bin(model, lo), _bin(model, hi)
    start = jnp.tile(jnp.maximum(model.edges[:-1]**3, cutoff), model.size.size//k)
    end = jnp.maximum(model.size**3, cutoff)
    high, low = hi**p, lo**p
    w = eject/((1.-1.e-6**p)*high)
    lost = jnp.clip(w*(low-1.e-6**p*high), 0., eject)
    interior = jnp.where(right > left+1, w, 0.)
    jumps = _add(model, jnp.maximum(right-1, 0), interior)-_add(model, left, interior)
    full = jax.lax.cumsum(jumps.reshape(-1, k), axis=1, reverse=True).ravel()
    full = jnp.maximum(full, 0.)

    def integrate(l, h, x, y):
        # x=l^p, y=h^p. Near coincident endpoints use the midpoint rule
        # to keep both moments positive even one float above a bin edge.
        width = (h-l)/h
        narrow = width < 1.e-7
        mass = jnp.where(narrow, p*y*width*(1.+.5*(1.-p)*width), y-x)
        count = jnp.where(narrow, 2.*mass/(h+l), (p/(1.-p))*(x/l-y/h))
        if model.area_optics is not None:
            area = p/(1./3.-p)*(x/jnp.cbrt(l)-y/jnp.cbrt(h))
            area = jnp.where(narrow, mass/jnp.cbrt(.5*(h+l)), area)
            return mass, count, area
        return mass, count

    a, b = start**p, end**p
    same = right == left
    last = integrate(jnp.where(same, lo, start[right]), hi, jnp.where(same, low, a[right]), high)
    first = integrate(lo, jnp.where(same, lo, end[left]), low, jnp.where(same, low, b[left]))
    mass, count, *area = (full*x + _add(model, left, w*y) + _add(model, right, w*z)
                          for x, y, z in zip(integrate(start, end, a, b), first, last))
    count /= (4.*np.pi/3.)*model.density
    if area:
        return mass, count, .75*area[0]/model.density, lost
    return mass, count, lost


def _cell(model, law, state, dt, volume, T, sigma, st):
    """One forward step. An ordered pair processes its first parent."""
    cutoff = law.cutoff**3
    a = radius(model, state)
    active = (a >= law.cutoff*(1.-1.e-12)) & (volume > 0.)
    n = jnp.where(active, state.number, 0.)
    a = jnp.maximum(a, law.cutoff)
    unit = (4.*np.pi/3.)*model.density
    m = jnp.where(active, _ratio(state.mass, n), unit*a**3)
    cube = (m/unit)[:, None]
    cross = None
    if model.area_optics is not None:
        first = grain_area.first(model, state)
        square = jnp.where(active, _ratio(state.area, np.pi*n), 0.)
        cross = square[:, None]+square+2.*first[:, None]*first
        shape = jnp.clip(square/a**2, 0., 1.)
        # Extend the open final bin to allow two of its largest grains to merge.
        k = len(model.edges)-1
        tail = grain_area.upper(model.edges[-2], square[k-1::k], a[k-1::k]**3)
        largest = 2.**(1./3.)*jnp.maximum(model.edges[-1], tail.max())
    slow, fast, f = _contacts(model, a, m, n, volume, T, sigma, st, dt, cross)
    # Very small changes move a fraction of a grain a finite distance.
    # The other fraction remains in place. Both M and N are exact.
    width = jnp.diff(model.edges**3)/model.edges[1:]**3
    delta = jnp.minimum(.05, jnp.tile(width, m.size//width.size))[:, None]

    merge = law.sticking*slow*jnp.where(m[:, None] > m, 1., .5*(m[:, None] == m))
    gain = m/m[:, None]
    step = jnp.maximum(gain, delta)
    moved = merge*(gain/step)
    remove = merge.sum(0)+moved.sum(1)
    coagulated = merge.sum(0)*m
    product = cube*(1.+step)
    dest = _bin(model, product)
    mass = _add(model, dest, moved*m[:, None]*(1.+step))
    number = _add(model, dest, moved)
    if cross is not None:
        # Weight the parents by the areas of their volume-equivalent spheres.
        w = jnp.cbrt(step)**2
        spread = (shape[:, None]+w*shape)/(1.+w)
        area = _product_area(model, dest, product, moved, spread, law.cutoff, largest)

    hits = law.shattering*fast
    eject = hits*m[:, None]*f
    step = jnp.maximum(f, jnp.minimum(delta, 1.-cutoff/cube))
    moved = hits*(f/step)
    remove += moved.sum((0, 2))
    remnant = moved*m[:, None]*(1.-step)
    product = cube*(1.-step)
    surviving = product >= cutoff*(1.-1.e-12)
    dest = _bin(model, product)
    kept = jnp.where(surviving, moved, 0.)
    mass += _add(model, dest, jnp.where(surviving, remnant, 0.))
    number += _add(model, dest, kept)
    products = (mass, number)
    if cross is not None:
        area += _product_area(model, dest, product, kept, shape[:, None], law.cutoff, largest)
        products += (area,)
    *pieces, lost = _fragments(model, .02*cube*f, eject, cutoff)
    lost += jnp.where(surviving, 0., remnant)

    debit = _ratio(remove, n)
    peak = debit.max()
    limit = jnp.maximum(1., peak)
    keep = jnp.maximum(0., 1.-debit/limit)
    after = model.state_type(*(keep*x+(y+z)/limit for x, y, z in zip(state, products, pieces)))
    return after, Processing(coagulated/limit, eject.sum((0, 2))/limit,
                             lost.sum((0, 2))/limit, peak)


@partial(jax.jit, static_argnames=("law",))
def collide(model, state, dt, volume, T, *, sigma=None, stokes=None, law=Collisions()):
    """Advance mixed bins by dt [s] in intrinsic volume [cm³] at T [K].

    Add turbulent motion to Brownian speeds with sigma [1D cm/s] and
    stokes [stopping / eddy time] per cohort. Phase inputs broadcast over
    the leading state axes. The returned Processing gives transfers [g].
    Retry with smaller dt when change > 1, as the step was shortened to
    dt / change for positivity. The wind uses its usual change tolerance.
    """
    if model.edges is None:
        raise ValueError("Grain collisions require dust.mixture(..., mixing=True)")
    if not isinstance(state, model.state_type):
        raise ValueError("Supply a grain state matching the model's area setting")
    if (sigma is None) != (stokes is None):
        raise ValueError("Supply both sigma and stokes for turbulent collisions")
    shape = state.mass.shape[:-1]
    dt, volume, T = (jnp.broadcast_to(q, shape) for q in (dt, volume, T))
    if sigma is not None:
        sigma = jnp.broadcast_to(sigma, shape)
        stokes = jnp.broadcast_to(stokes, state.mass.shape)
    solve = partial(_cell, model, law)
    for _ in shape:
        solve = jax.vmap(solve)
    return solve(state, dt, volume, T, sigma, stokes)
