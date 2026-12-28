"""Finite-speed mixing of the thermal adiabat s = p^(3/5)/rho.

J = M w stores the signed enthalpy flux in units of rho sigma h,
with h = gamma e. Only enthalpy crosses a face. The work against
the thermal pressure gradient comes from the local eddies.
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
    return 1.+abs(jnp.diff(x))/_safe(_pair(x))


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


def dilute(J, before, after, keep=1., *, axial=None, next_axial=None):
    """Remove the condensing fraction and decorrelate newly driven eddies."""
    old = keep*cascade.energy(_carriers(before, axial))
    new = cascade.energy(_carriers(after, axial if next_axial is None else next_axial))
    fraction = jnp.minimum(old, new)/_safe(new)
    return J*(keep*jnp.sqrt(fraction))[:, None]


def _waves(model, g, U, KL, J, dt, axial=None):
    carriers = None if axial is None else _carriers(KL, axial)
    y, link, cap = cascade.links(model, g, U, KL, carriers=carriers)
    e, k = y[:, 0], y[:, 1]
    m = U[:, 0]
    rho = m/g.volume
    s = ((GAMMA-1.)*rho*e)**(1./GAMMA)/rho
    alpha = GAMMA*e/s
    w = jnp.where(k > 0., jnp.clip(J[:, 0]/m, -LIMIT, LIMIT), 0.)
    R = cap[:, 1]/_safe(jnp.maximum(k[:-1], k[1:]))

    # Use smooth face means and correct for excess diffusion from upwinding.
    carrier = R*_harmonic_ratio(rho)
    rate = carrier*_harmonic_ratio(jnp.sqrt(k))*4.*link/_safe(carrier+jnp.hypot(carrier, 4.*link))
    jump = 2.*jnp.diff(s)/_pair(s)
    drift = .5*(_pair(w)-jump)
    harmonic = 2.*s[:-1]*s[1:]/_pair(s)
    # Predict the change in sigma from pressure work. A frozen carrier can
    # amplify short waves when k is small and the initial flux is large.
    work = -.5*dt*rate*harmonic*drift*jnp.diff(alpha)
    reserve = m*k if axial is None else _reserve(KL, axial)
    rate *= jnp.clip(1.+.5*work*_pair(1./_safe(reserve)), .5, 1.5)
    rate /= jnp.maximum(1., 3.*dt*rate/jnp.minimum(m[:-1], m[1:]))
    rate /= jnp.maximum(1., abs(drift)*jnp.maximum(1., rate/_safe(R))/LIMIT)
    return s, alpha, w, jump, rate, rate*harmonic*drift, cap[:, 0]/3.


def _balance(H, alpha):
    """Common energy transfer and the work received by each adjacent cell."""
    energy = jnp.pad(.5*H*_pair(alpha), 1)
    work = _pair(jnp.pad(-.5*H*jnp.diff(alpha), 1))
    return energy, work


def powers(model, g, U, KL, J, *, axial=None):
    """Instantaneous face power and cap [erg/s], cell work [erg/s] and limits."""
    _, alpha, w, _, rate, F, cap = _waves(model, g, U, KL, J, 0., axial)
    power, work = _balance(F, alpha)
    return dict(turbulent_power=power, turbulent_heat_cap=jnp.pad(cap, 1),
                turbulent_k_power=jnp.zeros_like(power), turbulent_k_cap=jnp.zeros_like(power),
                turbulent_blocked=jnp.pad(rate == 0., 1, constant_values=True),
                turbulent_flux_ratio=abs(w)/LIMIT, turbulent_flux_clipped=w != J[:, 0]/U[:, 0],
                entropy_work_rate=work)


def _budget(H, inventory, alpha, K):
    """Limit each face to spending at most a quarter of either eddy reserve."""
    # Bound the change in de/ds averaged over any shortened transfers.
    error = .5*alpha*_pair(jnp.pad(abs(H), 1))/inventory
    cost = .5*jnp.maximum(0., H*jnp.diff(alpha)+abs(H)*_pair(error))
    available = .25*jnp.minimum(K[:-1], K[1:])
    return jnp.where(cost > available, available/_safe(cost), 1.)


def _memory(w, jump, moved, mass, damping):
    """Propagate the signed imbalance, then relax it implicitly."""
    grad = jnp.pad(.5*moved*jump, 1)
    smooth = jnp.pad(.5*moved*jnp.diff(w), 1)
    # This second-order damping controls spatial changes in the carrier rate.
    mismatch = jnp.diff(jnp.pad(moved, 1))/mass
    trial = (1.-3.*mismatch**2)*w+(jnp.diff(smooth)-_pair(grad))/mass
    # tau_eff = tau (1 + |w_old|/LIMIT) (1 - |w_new|/LIMIT).
    z = abs(trial)/LIMIT
    t = damping/(1.+abs(w)/LIMIT)
    root = jnp.sqrt((1.+t-z)**2+4.*t*z)
    return 2.*trial/(1.+t+z+root)


def step(model, g, U, KL, J, dt, *, axial=None):
    """Return gas, eddies, memory, face energy, eddy work and decay [erg].

    With directional wakes, also return their new axial fraction.
    """
    mass = U[:, 0]
    KL, first = cascade.decay(model, mass, KL, .5*dt)
    K = _reserve(KL, axial)
    k, length = cascade.fields(mass, _carriers(KL, axial))
    s, alpha, w, jump, rate, F, _ = _waves(model, g, U, KL, J, dt, axial)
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

    damping = dt*jnp.sqrt(2.*k)/(3.*model.mixing*_safe(length))
    w = _memory(w, jump, dt*factor*rate, mass, damping)
    KL, last = cascade.decay(model, mass, KL, .5*dt)
    result = U, KL, (mass*w)[:, None], energy, work, first+last
    return result if axial is None else (*result, axial)
