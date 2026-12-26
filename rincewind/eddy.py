"""RT production and a two-equation Mach variance and length closure.

The local sources borrow length growth and drag from k–L models. Neither
scalar adds an energy reservoir to the Euler equations. See docs/eddy.md.
"""

import jax.numpy as jnp

from .physics import GAMMA


def production(X, rate, dt, model):
    """Bounded Duffell-type production at a frozen instability frequency."""
    ceiling = model.max_mach**2
    drive = model.seed + model.growth*X
    tau = dt*rate*(model.seed/ceiling + model.growth)
    denom = drive + model.growth*(ceiling-X)*jnp.exp(-tau)
    delta = (ceiling-X)*(-jnp.expm1(-tau))*drive/jnp.where(denom > 0., denom, 1.)
    return X+delta


def length(L, centers, model):
    """Physical turnover scale, including the seed scale of a quiet cell."""
    return jnp.clip(L, model.length_min*centers, model.length_max*centers)


def evolve(X, L, T, centers, active, rate, dt, model):
    """Split RT production around exact coupled length growth and decay.

    Only the positive-length_growth branch uses this update. At frozen
    sound speed, u = c_s sqrt(X) obeys du/dt = -drag u²/ell. The turnover
    frequency u/ell therefore decays as q0/(1 + b q0 t) until ell hits
    its upper bound. Continue at fixed ell for any remaining time.
    """
    sound = jnp.sqrt(GAMMA*T)
    ell = length(L, centers, model)
    rate = jnp.where(active, jnp.minimum(rate, sound/ell), 0.)
    X = production(X, rate, .5*dt, model)

    growth = model.length_growth
    drag = .5*model.decay
    b = growth+drag
    upper = jnp.where(active, model.length_max*centers, ell)
    tau = jnp.log1p(b*dt*sound*jnp.sqrt(X)/ell)
    # The smaller log-time ends either at dt or at the first cap crossing.
    free = jnp.minimum(tau, (b/growth)*jnp.log(upper/ell))
    scale = jnp.minimum(upper, ell*jnp.exp((growth/b)*free))
    remaining = jnp.expm1(tau-free)/b  # elapsed turnovers at cap-entry speed
    L = jnp.where(active & (X > 0.) & (dt > 0.), scale, L)
    X *= jnp.exp((-2*drag/b)*free)/(1.+drag*remaining)**2

    rate = jnp.minimum(rate, sound/scale)
    return production(X, rate, .5*dt, model), L
