"""Forward shock diagnostics on a synchronized spherical grid."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .physics import COLD, GAMMA


class Shock(NamedTuple):
    radius: float
    speed: float
    mach: float
    rho_pre: float
    v_pre: float
    T_pre: float
    T_post: float
    chi: float
    J: float


def find_shock(x, q, rsrc, cooling):
    """Find the outermost resolved shock in ambient gas. Return NaNs if absent.

    T_post samples the gas behind the jump. J and chi instead predict cooling
    immediately after an adiabatic jump, before any downstream losses.
    Both require T_pre > 1.5 T_cut. Only chi requires outward motion.
    """
    x, q = jnp.asarray(x), jnp.asarray(q)
    rho, v, p, wind = q.T
    T = p/rho
    i = jnp.arange(2, len(q)-2)  # candidate face between cells i-1 and i
    dv = -jnp.diff(v)
    peak = (dv[i-1] > dv[i-2]) & (dv[i-1] >= dv[i])
    compression = (p[i-1] > p[i]) & (rho[i-1] > rho[i])

    # Skip the smeared leading cell. Sample the least accelerated inflow
    # and the hottest of the first two cells behind the shock.
    pre = jnp.where(v[i+1] <= v[i+2], i+1, i+2)
    post = jnp.where(T[i-1] >= T[i-2], i-1, i-2)
    ambient = (x[post] >= rsrc) & (wind[post] < .5) & (wind[pre] < .5)
    sound = jnp.sqrt(GAMMA*T[pre])
    jump = v[post]-v[pre]
    # Reject noise and gradual compression spread over the whole stencil.
    sharp = (dv[i-1] > .025*sound) & (dv[i-1] > .3*jump)

    # Mass conservation gives the shock-frame upstream speed, even at stall.
    drho = rho[post]-rho[pre]
    relative = rho[post]*jump/jnp.where(drho > 0, drho, 1.)
    speed = v[pre]+relative
    shock = (drho > 0) & (T[post] > T[pre]) & (relative > sound)
    shock &= speed-v[post] < jnp.sqrt(GAMMA*T[post])
    valid = peak & compression & ambient & sharp & shock
    # A single broadened front can produce two peaks where the mesh coarsens.
    # Within one stencil width keep the stronger compression.
    strength = jnp.where(valid, dv[i-1], 0.)
    valid &= strength == jax.lax.reduce_window(strength, 0., jax.lax.max, (11,), (1,), "SAME")
    k = jnp.where(valid, i, 0).argmax()
    radius, speed = x[i[k]], speed[k]
    mach = jnp.where(valid[k], relative[k]/sound[k], 1.)
    a, b = pre[k], post[k]

    chi = J = jnp.nan
    if cooling is not None:
        C = 4*mach**2/(mach**2+3)
        pressure_jump = (5*mach**2-1)/4
        predicted = T[a]*pressure_jump/C
        rate = cooling.rate_at(T[a])
        J = pressure_jump*rate/(C**2*cooling.rate_at(predicted))
        J = jnp.where(T[a] > COLD*cooling.cutoff, J, jnp.nan)
        tcool = T[a]/((GAMMA-1)*rho[a]*rate)
        chi = jnp.where(speed > 0, J*tcool*speed/radius, jnp.nan)

    values = Shock(radius, speed, mach, rho[a], v[a], T[a], T[b], chi, J)
    return Shock(*(jnp.where(valid[k], value, jnp.nan) for value in values))
