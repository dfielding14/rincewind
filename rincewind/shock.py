"""Forward shock diagnostics on a synchronized radial grid."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .physics import COLD, GAMMA
from .radial import centers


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


def find_shock(x, q, rsrc, cooling, *, geometry=None, pressure_total=None):
    """Find the main jump in the outermost ambient shock. Return NaNs if absent.

    T_post samples the gas behind the jump. J and chi instead predict cooling
    immediately after an adiabatic jump, before any downstream losses.
    Both require T_pre > 1.5 T_cut. Only chi requires outward motion.
    For a Cascade archive pass q with thermal pressure and pressure_total
    with the full isotropic stress. Eddies compress adiabatically.
    """
    x, q = jnp.asarray(x), jnp.asarray(q)
    rho, v, thermal, wind = q.T
    p = thermal if pressure_total is None else jnp.asarray(pressure_total)
    T = thermal/rho
    c = jnp.sqrt(GAMMA*(p/rho))
    i = jnp.arange(2, len(q)-2)  # candidate face between cells i-1 and i
    dv = -jnp.diff(v)
    peak = (dv[i-1] > dv[i-2]) & (dv[i-1] >= dv[i])
    compression = (p[i-1] > p[i]) & (rho[i-1] > rho[i])

    # Skip the smeared cells next to the jump. Sample the least accelerated inflow
    # and the most accelerated of the first two cells behind the shock.
    pre = jnp.where(v[i+1] <= v[i+2], i+1, i+2)
    post = jnp.where(v[i-1] >= v[i-2], i-1, i-2)
    ambient = (x[post] >= rsrc) & (wind[post] < .5) & (wind[pre] < .5)
    sound = c[pre]
    jump = v[post]-v[pre]
    # Reject noise and gradual compression spread over the whole stencil.
    sharp = (dv[i-1] > .025*sound) & (dv[i-1] > .3*jump)

    # Mass conservation gives the shock-frame upstream speed, even at stall.
    drho = rho[post]-rho[pre]
    relative = rho[post]*jump/jnp.where(drho > 0, drho, 1.)
    speed = v[pre]+relative
    # Gas that cools at once ends up colder than the inflow, so do not require a temperature rise.
    shock = (drho > 0) & (relative > sound)
    shock &= speed-v[post] < c[post]
    valid = peak & compression & ambient & sharp & shock
    # A single broadened front can produce two peaks where the mesh coarsens.
    # Within one stencil width keep the stronger compression.
    strength = jnp.where(valid, dv[i-1], 0.)
    valid &= strength == jax.lax.reduce_window(strength, 0., jax.lax.max, (11,), (1,), "SAME")
    # A resolved precursor can extend many cells beyond the jump. A coarse
    # cell at its edge can create another peak in dv. While v and p both fall
    # continuously outward, use the largest velocity jump across the stencil.
    outer = jnp.where(valid, i, 0).max()
    connected = (dv[i-1] > 0) & (p[i-1] > p[i])
    inner = jnp.where((i < outer) & ~connected, i, 0).max()
    k = jnp.where(valid & (i > inner), jump, 0.).argmax()
    radius, speed = x[i[k]], speed[k]
    # Conduction changes the gas just ahead. Report the inflow from where T varies more slowly than r^30.
    # If there is none (argmax gives 0) or the front is subsonic there, keep the gas next to the jump.
    # shortcut: this can skip the layer where the inflow cools, limit it to the conduction length if that mass matters.
    level = abs(jnp.diff(jnp.log(T))) < 30*jnp.diff(jnp.log(centers(x, geometry=geometry)))
    mach = (speed-v)/c
    a, b = (level & (jnp.arange(len(level)) >= pre[k])).argmax(), post[k]
    a = jnp.where((a >= pre[k]) & (mach[a] > 1), a, pre[k])
    mach = jnp.where(valid[k], mach[a], 1.)

    chi = J = jnp.nan
    if cooling is not None:
        C = 4*mach**2/(mach**2+3)
        pressure_jump = (5*mach**2-1)/4
        if pressure_total is not None:
            # Pk,post/Pk,pre = C^gamma. Shock dissipation heats the gas.
            pressure_jump += (pressure_jump-C**GAMMA)*(p[a]-thermal[a])/thermal[a]
        predicted = T[a]*pressure_jump/C
        rate = cooling.rate_at(T[a])
        J = pressure_jump*rate/(C**2*cooling.rate_at(predicted))
        J = jnp.where(T[a] > COLD*cooling.cutoff, J, jnp.nan)
        tcool = T[a]/((GAMMA-1)*rho[a]*rate)
        chi = jnp.where(speed > 0, J*tcool*speed/radius, jnp.nan)

    values = Shock(radius, speed, mach, rho[a], v[a], T[a], T[b], chi, J)
    return Shock(*(jnp.where(valid[k], value, jnp.nan) for value in values))
