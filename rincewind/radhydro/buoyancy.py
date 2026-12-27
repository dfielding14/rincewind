"""Pressure work on dilute, pressure-confined cloudlets (shell integrals, cgs).

Cloud energy includes enthalpy H. Adiabatic motion gives dh = dP/rho_c.
The pressure force cancels the spatial part of dh in the cloud's total
energy. Only the local time derivative of P changes that energy.
"""

import jax
import jax.numpy as jnp

from ..physics import GAMMA
from .gas import primitive_gas


BETA = (GAMMA-1.)/GAMMA


def pressure(g, U, at=None):
    """Total confining pressure [dyn/cm²], optionally at new mesh centers."""
    P = primitive_gas(g, U)[:, 2]
    if at is None:
        return P
    # Compare pressures at the same physical radius even when cells move.
    r = jnp.asarray(g.center)
    i = jnp.clip(jnp.searchsorted(r, at, side="right")-1, 0, len(r)-2)
    w = (at-r[i])/(r[i+1]-r[i])
    return P[i]*jnp.exp(w*jnp.log(P[i+1]/P[i]))


def eddies(g, before, after, KL):
    """Hold each population's pressure fraction and L sqrt(k) fixed during work."""
    ratio = pressure(g, after)/pressure(g, before)
    factors = jnp.stack((ratio, jnp.sqrt(ratio)), axis=-1)
    return KL*jnp.tile(factors, KL.shape[1]//2)


def _cloud(g, C):
    m, p = C[..., 0], C[..., 1]
    u = p/jnp.where(m > 0., m, 1.)
    H = C[..., 2] - (m*g.phi + .5*p*u)
    return u, H


def _gradient(g, U):
    """d ln(P) / dr on a nonuniform mesh, one-sided at the ends."""
    P = pressure(g, U)
    dx = jnp.diff(g.center)
    s = jnp.log(P[1:]/P[:-1])/dx
    interior = (s[1:]*dx[:-1]+s[:-1]*dx[1:])/(dx[:-1]+dx[1:])
    return jnp.concatenate((s[:1], interior, s[-1:]))


def _motion(g, U, C):
    u, H = _cloud(g, C)
    m = C[..., 0]
    h = H/jnp.where(m > 0., m, 1.)
    a = jnp.sqrt(jnp.where(m > 0., u*u+2*h, 1.))
    rate = jnp.where(m > 0., BETA*a*_gradient(g, U), 0.)
    return u, H, a, rate


def limit(g, U, C):
    """Seconds for at most one e-fold in h at a frozen pressure gradient."""
    return 1./jnp.max(abs(_motion(g, U, C)[-1]))


def kick(g, U, C, dt):
    """Transfer pressure impulse [g cm/s] to each class, conserving energy.

    At fixed gradient and potential, a² = u² + 2h is constant. Integrate
    du/dt = -beta h d ln(P)/dr exactly. This keeps h positive and avoids
    subtracting two nearly equal velocities to find the impulse.
    """
    u, H, a, rate = _motion(g, U, C)
    t = jnp.tanh(.5*dt*rate)
    impulse = -2*H*t/(a-u*t)
    return U.at[:, 1].add(-impulse.sum(0)), C.at[..., 1].add(impulse), impulse


def compress(g, U, C, previous):
    """Adjust H for the pressure change at fixed radius. Return cloud work [erg].

    Each class gains H(z-1), with z = (P_final/P_previous)^beta.
    Subtracting this work from the diffuse gas gives one scalar equation
    per cell, z^(5/2) + load (z-1) = P_trial/P_previous. It is increasing
    and convex. Newton iterates from an upper bound stay above the root.
    """
    _, H = _cloud(g, C)
    ratio = pressure(g, U)/previous
    load = (GAMMA-1.)*H.sum(0)/(previous*g.volume)
    upper = jnp.minimum((ratio+load)**BETA, 1.+ratio/jnp.where(load > 0., load, 1.))

    def improve(_, z):
        power = z*jnp.sqrt(z)
        residual = z*power + load*(z-1.) - ratio
        return z - residual/(power/BETA + load)

    z = jax.lax.fori_loop(0, 5, improve, upper)
    work = H*(z-1.)
    return U.at[:, 2].add(-work.sum(0)), C.at[..., 2].add(work), work
