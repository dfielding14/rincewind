"""Finite-speed mixing of the thermal adiabat s = p^(3/5)/rho.

J stores mass times the signed flux imbalance w. There is one column
for a joint flux or two for stellar and wake currents. Only enthalpy
crosses a face. Pressure work is shared by the local active eddies.
See docs/entropy-mixing.md for the closure and discrete bounds.
"""

import jax.numpy as jnp

from .. import cascade
from ..physics import GAMMA

LIMIT = .2
SIGNAL = 1.10  # In units of the adiabatic sound speed of gas plus eddies.
AXIAL_SIGNAL = 1.11  # In units of the frozen sound speed along the tube.


def _safe(x):
    return jnp.where(x > 0., x, 1.)


def _pair(x):
    return x[:-1]+x[1:]


def _harmonic_ratio(x):
    """Convert a face minimum to the harmonic mean, preserving closed faces."""
    return 1.+abs(jnp.diff(x, axis=0))/_safe(_pair(x))


def _carriers(KL, axial):
    """Use the axial variance for both the mixing speed and the length weights."""
    if axial is None:
        return KL
    return jnp.column_stack((KL[:, :2], KL[:, 2:]*(3.*axial[:, None])))


def _reserve(KL, axial):
    """Include stellar, isotropic wake and excess axial wake energy in work."""
    if axial is None:
        return cascade.energy(KL)
    return KL[:, 0]+jnp.minimum(3.*axial, 1.)*KL[:, 2]


def _dot(a, b):
    return (a*b).sum(axis=1)


def _norm(x):
    return abs(x[:, 0]) if x.shape[1] == 1 else jnp.sqrt(_dot(x, x))


def dilute(J, before, after, keep=1., *, axial=None, next_axial=None):
    """Remove the condensing fraction and decorrelate newly driven eddies."""
    old = _carriers(before, axial)
    new = _carriers(after, axial if next_axial is None else next_axial)
    if J.shape[1] == 1:
        old, new = cascade.total(old), cascade.total(new)
    keep = jnp.asarray(keep)[..., None]
    old, new = keep*old[:, ::2], new[:, ::2]
    return J*(keep*jnp.sqrt(jnp.minimum(old, new)/_safe(new)))


def _waves(model, g, U, KL, J, dt, axial=None):
    carriers = None if axial is None else _carriers(KL, axial)
    e, k, length, links, R = cascade._link_rates(
        model, g, U, KL, carriers=carriers, separate=J.shape[1] == 2)
    m = U[:, 0]
    rho = m/g.volume
    s = ((GAMMA-1.)*rho*e)**(1./GAMMA)/rho
    alpha = GAMMA*e/s

    # The upwind wave propagates along the local vector of carrier speeds.
    # Target the sum of the two diffusivities in a weak steady gradient.
    ratio = _harmonic_ratio(jnp.sqrt(k))
    if J.shape[1] == 2:
        speed = R*ratio
        magnitude = _norm(speed)
        n = speed/_safe(magnitude)[:, None]
        R, link = _norm(R), links.sum(axis=1)
        ratio = magnitude/_safe(R)
    else:
        n = jnp.ones_like(R[:, None])
        link = links
        k, length = k[:, None], length[:, None]
    w = jnp.where(k > 0., J/m[:, None], 0.)
    w /= jnp.maximum(1., _norm(w)/LIMIT)[:, None]
    carrier = R*_harmonic_ratio(rho)
    rate = carrier*ratio*4.*link/_safe(carrier+jnp.hypot(carrier, 4.*link))
    jump = 2.*jnp.diff(s)/_pair(s)
    drift = .5*(_dot(n, _pair(w))-jump)
    harmonic = 2.*s[:-1]*s[1:]/_pair(s)
    # Predict the change in sigma from pressure work. A frozen carrier can
    # amplify short waves when k is small and the initial flux is large.
    work = -.5*dt*rate*harmonic*drift*jnp.diff(alpha)
    rate *= jnp.clip(1.+.5*work*_pair(1./_safe(_reserve(KL, axial))), .5, 1.5)
    rate /= jnp.maximum(1., 3.*dt*rate/jnp.minimum(m[:-1], m[1:]))
    rate /= jnp.maximum(1., abs(drift)*jnp.maximum(1., rate/_safe(R))/LIMIT)
    cap = R*jnp.maximum(e[:-1], e[1:])/3.
    damping = dt*jnp.sqrt(2.*k)/(3.*model.mixing*_safe(length))
    return s, alpha, w, n, jump, rate, rate*harmonic*drift, cap, damping, links


def _balance(H, alpha):
    """Common energy transfer and the work received by each adjacent cell."""
    energy = jnp.pad(.5*H*_pair(alpha), 1)
    work = _pair(jnp.pad(-.5*H*jnp.diff(alpha), 1))
    return energy, work


def powers(model, g, U, KL, J, *, axial=None):
    """Instantaneous face power and cap [erg/s], cell work [erg/s] and limits."""
    s, alpha, w, n, jump, rate, F, cap, _, links = _waves(model, g, U, KL, J, 0., axial)
    power, work = _balance(F, alpha)
    p = dict(turbulent_power=power, turbulent_heat_cap=jnp.pad(cap, 1),
             turbulent_k_power=jnp.zeros_like(power), turbulent_k_cap=jnp.zeros_like(power),
             turbulent_blocked=jnp.pad(rate == 0., 1, constant_values=True),
             turbulent_flux_ratio=_norm(w)/LIMIT,
             turbulent_flux_clipped=jnp.any(w != J/U[:, :1], axis=1), entropy_work_rate=work)
    if J.shape[1] == 2:
        scale = rate*_pair(alpha)*s[:-1]*s[1:]/_pair(s)
        # Split the numerical gradient flux by conductance, recovering
        # each diffusivity in a uniform, weak steady gradient.
        share = links/_safe(links.sum(axis=1, keepdims=True))
        currents = .5*scale[:, None]*(n*_pair(w)-jump[:, None]*share)
        p.update(turbulent_power_stellar=jnp.pad(currents[:, 0], 1),
                 turbulent_power_wake=jnp.pad(currents[:, 1], 1))
    return p


def _budget(H, inventory, alpha, K):
    """Limit each face to spending at most a quarter of either eddy reserve."""
    # Bound the change in de/ds averaged over any shortened transfers.
    error = .5*alpha*_pair(jnp.pad(abs(H), 1))/inventory
    cost = .5*jnp.maximum(0., H*jnp.diff(alpha)+abs(H)*_pair(error))
    available = .25*jnp.minimum(K[:-1], K[1:])
    return jnp.where(cost > available, available/_safe(cost), 1.)


def _memory(w, n, jump, moved, mass, damping):
    """Propagate the signed imbalances and contract their joint norm."""
    def pad(x):
        return jnp.pad(x, ((1, 1), (0, 0)))

    link = moved[:, None]*n
    grad = pad(.5*link*jump[:, None])
    smooth = pad(.5*link*_dot(n, jnp.diff(w, axis=0))[:, None])
    # This second-order damping controls spatial changes in the carrier vector.
    mismatch = jnp.diff(pad(link), axis=0)/mass[:, None]
    trial = w-3.*mismatch*_dot(mismatch, w)[:, None]
    trial += (jnp.diff(smooth, axis=0)-_pair(grad))/mass[:, None]
    # Apply each clock to the trial magnitude. Each component shrinks by
    # at least the factor needed to project the vector into the flux cap.
    z = _norm(trial)[:, None]/LIMIT
    t = damping/(1.+_norm(w)[:, None]/LIMIT)
    root = jnp.sqrt((1.+t-z)**2+4.*t*z)
    return 2.*trial/(1.+t+z+root)


def step(model, g, U, KL, J, dt, *, axial=None):
    """Return gas, eddies, memory, face energy, eddy work and decay [erg].

    With directional wakes, also return their new axial fraction.
    """
    mass = U[:, 0]
    KL, first = cascade.decay(model, mass, KL, .5*dt)
    K = _reserve(KL, axial)
    s, alpha, w, n, jump, rate, F, _, damping, _ = _waves(model, g, U, KL, J, dt, axial)
    factor = _budget(dt*F, mass*s, alpha, K)
    H = dt*factor*F
    x = -jnp.diff(jnp.pad(H, 1))/(mass*s)
    # Secant de/ds for e proportional to s^gamma at fixed density.
    denom = jnp.where(x != 0., GAMMA*x, 1.)
    mean = jnp.where(x != 0., jnp.expm1(GAMMA*jnp.log1p(x))/denom, 1.)
    energy, work = _balance(H, alpha*mean)
    U = U.at[:, 2].add(-jnp.diff(energy))
    growth = 1.+work/_safe(K)
    if axial is None:
        KL *= growth[:, None]
    else:
        # Scale all motions with an axial component. The purely transverse
        # excess, both lengths and axial variance weights stay fixed.
        active = jnp.minimum(3.*axial, 1.)
        wake = (1.-active)+active*growth
        KL = jnp.column_stack((KL[:, :2]*growth[:, None], KL[:, 2:]*wake[:, None]))
        axial = jnp.where((KL[:, 2] > 0.) & (active < 1.), axial*growth/wake, axial)

    w = _memory(w, n, jump, dt*factor*rate, mass, damping)
    KL, last = cascade.decay(model, mass, KL, .5*dt)
    result = U, KL, mass[:, None]*w, energy, work, first+last
    return result if axial is None else (*result, axial)
