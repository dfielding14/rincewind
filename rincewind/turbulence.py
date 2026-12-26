"""One-equation heat mixing at a wind contact. See docs/turbulence.md."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .physics import GAMMA


class Turbulence(NamedTuple):
    """Duffell-type growth, turnover decay and diffusivity of turbulent Mach squared."""

    seed: float = 1.18e-5
    growth: float = 1.2
    decay: float = 1.
    mixing: float = .102
    max_mach: float = .3
    initial_mach: float = 0.


def model_for(option):
    """Normalize solver options, including the list stored by a checkpoint claim."""
    if option is None or option is False:
        return None
    if option is True:
        option = Turbulence()
    if isinstance(option, list) and len(option) == len(Turbulence._fields):
        option = Turbulence(*option)
    if not isinstance(option, Turbulence):
        raise ValueError("Set turbulence to True or a Turbulence configuration")
    if not (np.all(np.isfinite(option)) and min(option) >= 0 and
            0 < option.max_mach <= 1. and option.initial_mach <= option.max_mach):
        raise ValueError("Use nonnegative finite turbulence parameters and 0 <= initial_mach <= max_mach <= 1, max_mach > 0")
    return option


def eligible(rho, p, v, wind):
    """Cells connected to the wind contact, strictly inside two compressions.

    Work in velocity differences, including for retreating shocks. With no
    wind tracer (isolated transport tests), only the local shock guard applies.
    """
    sound = jnp.sqrt(GAMMA*p/rho)
    dp, drho = jnp.diff(p), jnp.diff(rho)
    # The less dense side is upstream at a compressive shock. Normalizing by
    # the cold shell sound speed instead can misidentify its cooling edge.
    incoming = jnp.where(drho > 0., sound[:-1], sound[1:])
    dv = -jnp.diff(v)
    drop = dv/incoming
    compress = (drop > .025) & (abs(dp) > .025*jnp.minimum(p[1:], p[:-1])) & (dp*drho > 0.)
    # Also veto strong converging flow if cooling has erased the pressure jump.
    shock = compress | (drop > .25)
    # Mask two cells on either side of every suspect face.
    bad = jnp.pad(shock, (1, 0)) | jnp.pad(shock, (0, 1))
    bad |= jnp.pad(bad[:-1], (1, 0)) | jnp.pad(bad[1:], (0, 1))
    if wind is None:
        return ~bad

    i = jnp.arange(len(rho))
    face = i[1:]
    contact = jnp.where((wind[:-1] >= .5) & (wind[1:] < .5), face, 0).max()
    # Demand two resolved, correctly oriented shocks. Check a wider stencil
    # for a supersonic incoming stream in the shock frame using mass balance.
    left, right = jnp.maximum(face-2, 0), jnp.minimum(face+1, len(rho)-1)
    reverse = face < contact
    pre = jnp.where(reverse, left, right)
    post = jnp.where(reverse, right, left)
    jump = v[left]-v[right]
    same_material = (wind[pre] >= .5) == reverse
    same_material &= (wind[post] >= .5) == reverse
    # A smooth isentropic compression can pass the Mach and jump tests.
    # Require a peak carrying a substantial fraction of the compression
    # in a five-face stencil and a change in entropy (either sign for cooling).
    total = jax.lax.reduce_window(jnp.maximum(dv, 0.), 0., jax.lax.add, (5,), (1,), "SAME")
    peak = (dv > jnp.pad(dv[:-1], (1, 0))) & (dv >= jnp.pad(dv[1:], (0, 1)))
    localized = peak & (dv > .3*total) & (face >= 3) & (face <= len(rho)-3)
    dlogK = jnp.log(p[post]/p[pre]) - GAMMA*jnp.log(rho[post]/rho[pre])
    resolved = (shock & localized & (abs(dlogK) > 1.e-4) & same_material &
                (rho[post] > 1.08*rho[pre]) & (p[post] > 1.08*p[pre]) &
                (rho[post]*jump > sound[pre]*(rho[post]-rho[pre])))
    bracket = jnp.any(resolved & reverse) & jnp.any(resolved & ~reverse)

    # Stop at the FIRST local veto, even with multiple detached shocks.
    # Suppress unrecognized fast streams in the frame of the contact.
    contact_v = .5*(v[contact-1]+v[contact])
    bad |= abs(v-contact_v) >= sound
    lo = jnp.where(bad & (i < contact), i, -1).max()
    hi = jnp.where(bad & (i >= contact), i, len(rho)).min()
    return bracket & (lo < contact-1) & (hi > contact) & (i > lo) & (i < hi)


def growth_rate(rho, p, X, centers, active, model):
    """Average the two one-sided RT frequencies, omitting forbidden stencils."""
    dp = jnp.diff(p)
    # Roundoff in P = rho T must not seed an isobaric contact.
    dp = jnp.where(abs(dp) > 8*jnp.finfo(p.dtype).eps*(p[1:]+p[:-1]), dp, 0.)
    root = jnp.sqrt(jnp.maximum(0., -dp*jnp.diff(rho)))/jnp.diff(centers)
    root = jnp.where(active[:-1] & active[1:], root, 0.)
    rate = .5*(jnp.pad(root, (1, 0)) + jnp.pad(root, (0, 1)))/rho
    # Unresolved gradients must not drive the largest eddies faster than
    # their acoustic crossing time. The seed sets a minimum scale at X = 0.
    length = centers*jnp.sqrt(jnp.maximum(X, model.seed))
    return jnp.minimum(rate, jnp.sqrt(GAMMA*p/rho)/jnp.maximum(length, 1.e-30))


def evolve(X, T, rho, centers, active, dt, model):
    """Exact decay and bounded logistic growth at frozen RT frequency."""
    rate = growth_rate(rho, rho*T, X, centers, active, model)
    decay = jnp.exp(-.5*dt*model.decay*jnp.sqrt(GAMMA*T)/centers)
    y = X*decay
    ceiling = model.max_mach**2
    drive = model.seed + model.growth*y
    tau = dt*rate*(model.seed/ceiling + model.growth)
    denom = drive + model.growth*(ceiling-y)*jnp.exp(-tau)
    delta = (ceiling-y)*(-jnp.expm1(-tau))*drive/jnp.where(denom > 0., denom, 1.)
    return (y+delta)*decay


def links(T, rho, X, edges, centers, active, model):
    """Separate turbulent heat and scalar links with eddy-speed flux bounds."""
    r = edges[1:-1]
    area = 4*jnp.pi*r**2
    # A turbulent cell can entrain quiet gas within the eligible layer.
    variance = .5*(X[:-1]+X[1:])
    speed = jnp.sqrt(GAMMA*jnp.minimum(T[:-1], T[1:])*variance)
    speed = jnp.where(active[:-1] & active[1:], speed, 0.)
    D = model.mixing*r*speed*jnp.sqrt(variance)
    resistance = (r-centers[:-1])/rho[:-1] + (centers[1:]-r)/rho[1:]
    base = area*D/resistance
    p = T*rho
    heat_cap = area*speed*jnp.minimum(p[:-1], p[1:])
    scalar_cap = area*speed*jnp.minimum(rho[:-1], rho[1:])*jnp.maximum(X[:-1], X[1:])

    def limit(y, cap):
        jump = abs(jnp.diff(y))
        return jnp.where(jump > 0., jnp.minimum(base, cap/jnp.maximum(jump, 1.e-100)), base)

    return limit(T, heat_cap), heat_cap, limit(X, scalar_cap), scalar_cap


def exchange(y, capacity, link, cap, dt, maximum=None):
    """Conservative backward Euler for frozen links, solved for face transfers.

    Solve for H = dt*link*(y'_L-y'_R), with C y' = C y - diff(H).
    Scaling each row to unit diagonal keeps very large conductances out
    of the matrix. Uniform y and blocked links give exact zeros.
    """
    left, right = capacity[:-1], capacity[1:]
    reduced = left*right/(left+right)
    b = dt*link
    weight = reduced*(b/(b+reduced))
    lo = (-weight/left).at[0].set(0.)
    hi = (-weight/right).at[-1].set(0.)
    H = jax.lax.linalg.tridiagonal_solve(lo, jnp.ones_like(weight), hi, (-weight*jnp.diff(y))[:, None])[:, 0]
    # Neighboring links can steepen an initially flat gradient. Reimpose
    # the speed bound and allow each face at most half the donor inventory.
    export = .5*capacity*y
    plus = jnp.minimum(dt*cap, export[:-1])
    minus = jnp.minimum(dt*cap, export[1:])
    if maximum is not None:
        room = .5*capacity*jnp.maximum(maximum-y, 0.)
        plus = jnp.minimum(plus, room[1:])
        minus = jnp.minimum(minus, room[:-1])
    H = jnp.pad(jnp.clip(H, -minus, plus), (1, 1))
    return y-jnp.diff(H)/capacity, H


def mix(T, rho, v, X, mass, edges, centers, dt, model, wind=None):
    """Update temperature and turbulent variance at fixed mass. Return face heat."""
    active = eligible(rho, rho*T, v, wind)
    X = evolve(X, T, rho, centers, active, .5*dt, model)
    heat, hcap, scalar, scap = links(T, rho, X, edges, centers, active, model)
    final, H = exchange(T, mass/(GAMMA-1), heat, hcap, dt)
    X, _ = exchange(X, mass, scalar, scap, dt, model.max_mach**2)
    X = evolve(X, final, rho, centers, active, .5*dt, model)
    return final, X, H


def advected(mass_flux, X, reservoir):
    """Conservative donor-cell transport with the ALE Riemann mass flux."""
    left = jnp.concatenate((X[:1], X))
    outer = X[-1:] if reservoir is None else jnp.zeros_like(X[-1:])
    right = jnp.concatenate((X, outer))
    return mass_flux*jnp.where(mass_flux >= 0., left, right)


def diagnostics(T, rho, v, X, edges, centers, model, wind=None):
    """Instantaneous variance, nominal D, RT frequency and allowed face powers."""
    active = eligible(rho, rho*T, v, wind)
    heat, _, _, _ = links(T, rho, X, edges, centers, active, model)
    return dict(turbulent_mach2=X, turbulent_diffusivity=model.mixing*centers*jnp.sqrt(GAMMA*T)*X,
                turbulent_growth_rate=growth_rate(rho, rho*T, X, centers, active, model),
                turbulent_blocked=~jnp.pad(active[1:] & active[:-1], (1, 1)),
                turbulent_conductance=jnp.pad(heat, (1, 1)),
                turbulent_power=jnp.pad(-heat*jnp.diff(T), (1, 1)))
