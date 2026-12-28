"""Positive implicit updates for ionization, recombination and Auger jumps."""

import jax
import jax.numpy as jnp

from ..radiation.atoms import K_B


def _particles(net, x, depleted):
    """Atoms, ions and molecules per gram, excluding free electrons."""
    if depleted:
        return x @ net.weight
    # Fixed nuclei per gram. Each bound H₂ replaces two atoms.
    pairs = jnp.where(net.binding[-1] < 0., x[..., -1]*net.weight[-1], 0.)
    return net.nuclei.sum()-pairs


def thermal(net, density, pressure, x, *, depleted=False):
    """Electron density [cm⁻³] and T [K]. Use depleted=True for variable abundances."""
    ne = density*(x @ net.electrons)
    T = pressure/(K_B*(ne+density*_particles(net, x, depleted)))
    return ne, T


def interval(knots, temperature):
    """Indices and weights for positive interpolation linear in log10(T)."""
    logT = jnp.log10(temperature)
    i = jnp.clip(jnp.searchsorted(knots, logT)-1, 0, len(knots)-2)
    w = jnp.clip((logT-knots[i])/(knots[i+1]-knots[i]), 0., 1.)
    return i, w


def linear(table, at):
    i, w = at
    return (1-w[:, None])*table[i] + w[:, None]*table[i+1]


def spectrum(net, at, density):
    """Group photon emission per cell using the same weights as the rates.

    density is the integral of n_e times each instantaneous ionic density.
    """
    bands = jnp.asarray(net.bands)

    def emission(row):
        i, w, pairs = row
        return (1-w)*(pairs @ bands[i]) + w*(pairs @ bands[i+1])

    # Avoid materializing two copies of every ion spectrum on the CPU.
    rows = (*at, density)
    if jax.default_backend() == "cpu":
        return jax.lax.map(emission, rows)
    return jax.vmap(emission)(rows)


@jax.jit
def solve(x, up, down, jump, dt):
    """Backward Euler for rates from q to q+1, q-1 and q+2 in s^-1.

    Eliminate columns in order of increasing charge. The unused part of
    each diagonal and the fraction passed up two stages are carried to
    the next pivot. This avoids subtracting nearly equal large rates.
    All terms are nonnegative even when dt is far longer than a reaction.
    """
    def forward(prev, row):
        rest, skip, enter, later = prev
        old, ion, rec, auger = row
        ion = ion + rec*skip
        diagonal = 1 + rec*rest
        pivot = diagonal + ion + auger
        rhs = old+enter
        f = rhs/pivot
        return (diagonal/pivot, auger/pivot, f*ion+later, f*auger), (f, pivot, rec)

    def backward(arrival, row):
        f, pivot, rec = row
        population = f + arrival/pivot
        return rec*population, population

    zero = jnp.zeros_like(x[:, 0])
    rows = (x.T, dt*up.T, dt*down.T, dt*jump.T)
    _, reduced = jax.lax.scan(forward, (zero,)*4, rows)
    _, result = jax.lax.scan(backward, zero, reduced, reverse=True)
    return result.T


def photo(net, flux):
    return (flux @ (net.sigma-net.double).T, flux @ net.double.T)


def advance(net, x, ne, at, light, dt, extra=None, *, depleted=False, survive=None, pair=None):
    ion, auger = light
    up = ne[:, None]*linear(net.impact, at) + ion
    down = ne[:, None]*linear(net.alpha, at)
    if extra is not None:
        up = up+extra[0]
        down = down+extra[1]
    if survive is not None:
        # For a diagonal grain sink S, solve for N* = (1 + dt S) N_end.
        # Outgoing gas rates act on N_end = survive N*. The sum of N*
        # still counts every nucleus, including those deposited on solids.
        up, down, auger = up*survive, down*survive, auger*survive
    if pair is None:
        result = solve(x, up, down, auger, dt)
    else:
        # Order the H chain H₂ ↔ H I ↔ H II within the positive solve.
        # All three populations count H nuclei and none deposit on grains.
        form, breakup = pair
        down = down.at[:, 0].set(form)
        up = up.at[:, -1].set(breakup)
        rows = (jnp.roll(a, 1, axis=1) for a in (x, up, down, auger))
        result = jnp.roll(solve(*rows, dt), -1, axis=1)
    if depleted or survive is not None:
        # Preserve the number of nuclei still in the gas phase.
        total = result @ net.members
        ratio = (x @ net.members) / jnp.where(total > 0., total, 1.)
        result = result * ratio[:, net.element]
        return result if survive is None else result*survive
    return result / (result @ net.members)[:, net.element]


# Far longer than any finite reaction time in the supported plasmas.
STEADY = 1.e80


def neutral(net):
    """Atomic neutral stages. Bound H₂ has negative binding energy."""
    return (net.electrons == 0.) & (net.binding >= 0.)


@jax.jit
def equilibrium(net, temperature, nH, flux):
    """Solve charge neutrality for given T, nH and scalar flux [photons/cm²/s]."""
    at = interval(net.logT, temperature)
    light = photo(net, flux)
    x = jnp.broadcast_to(neutral(net), (len(nH), len(net.weight))).astype(float)
    rho = nH/net.nuclei[0]
    ceiling = (net.members.T @ net.electrons).sum()/net.nuclei[0]

    def fractions(log_ne):
        return advance(net, x, nH*jnp.exp(log_ne), at, light, STEADY)

    def bisect(i, bounds):
        lo, hi = bounds
        mid = .5*(lo+hi)
        more = rho*(fractions(mid) @ net.electrons) > nH*jnp.exp(mid)
        return jnp.where(more, mid, lo), jnp.where(more, hi, mid)

    bounds = jnp.full_like(nH, -80.), jnp.full_like(nH, jnp.log(ceiling))
    lo, hi = jax.lax.fori_loop(0, 45, bisect, bounds)
    return fractions(.5*(lo+hi))


def at_pressure(net, density, pressure, x, light, extra=None, *, depleted=False):
    """Equilibrium at the hydro pressure, with an ion-dependent particle count.

    Use fixed-point steps near the root. Bisect when the estimate crosses a
    bracket or iteration is slow, e.g. at the H recombination temperature.
    """
    n = density*_particles(net, x, depleted)
    first = density*(x @ net.electrons)
    zero = jnp.zeros_like(n)
    maximum = density*net.electrons.sum()
    if depleted:
        # Even an enriched gram has at most Z free electrons per nucleus.
        Z = net.atomic_numbers
        bare = density*(x @ (net.weight*Z[net.element]))
        maximum = jnp.maximum(maximum, bare)

    def repeat(y):
        i, lo, hi, ne, _, _ = y
        T = pressure/(K_B*(ne+n))
        at = interval(net.logT, T)
        new = advance(net, x, jnp.maximum(ne, n*1.e-30), at, light, STEADY, extra,
                      depleted=depleted)
        guess = density*(new @ net.electrons)
        # Resolve the relative electron count even in mostly neutral gas.
        scale = jnp.clip(jnp.maximum(guess, ne), 1.e-12*n, n)
        delta = (guess-ne)/scale
        lo = jnp.where(delta > 0, ne, lo)
        hi = jnp.where(delta < 0, ne, hi)
        inside = (guess >= lo) & (guess <= hi) & (i < 6)
        # Logarithmic bisection reaches very weak ionization quickly.
        wide = hi > 100*jnp.maximum(lo, 1.e-30*n)
        mid = jnp.where(wide, jnp.sqrt(hi*jnp.maximum(lo, 1.e-30*n)), .5*(lo+hi))
        next_ne = jnp.where(inside, guess, mid)
        ne = jnp.where(abs(delta) < 1.e-8, ne, next_ne)
        return i+1, lo, hi, ne, new, jnp.max(abs(delta))

    initial = (0, zero, maximum, first, x, 1.)
    y = jax.lax.while_loop(lambda s: (s[0] < 60) & (s[-1] > 1.e-8), repeat, initial)
    return y[-2], y[-1]


def imbalance(net, x, ne, at, light):
    """Fractional imbalance of electron creation and capture at equilibrium.

    Electron transfer between ions cancels. Fast transfer can hide a
    drift in electron abundance if we only check the individual rates.
    """
    freed = light[0] + 2*light[1] + ne[:, None]*linear(net.impact, at)
    captured = ne[:, None]*linear(net.alpha, at)
    gain = (x*freed) @ net.weight
    loss = (x*captured) @ net.weight
    return abs(gain-loss)/jnp.maximum(1.e-60, gain+loss)
