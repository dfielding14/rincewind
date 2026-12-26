"""Pressure-confined clouds following Fielding & Bryan (2022), section 3.

https://doi.org/10.3847/1538-4357/ac2f41
"""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .physics import GAMMA

# Recovering pressure subtracts kinetic and potential energy. Small errors
# at either temperature threshold must not switch on a finite source.
TEMPERATURE_RTOL = 1.e-10


@dataclass(frozen=True)
class Clouds:
    """Cold injection rate, launch speed, individual launch mass and fixed P/rho.

    f_turb sets the turbulent speed relative to the slip speed. f_mix and
    f_cool set the areas for shredding and condensation. c_drag sets the
    ram-pressure force. The area factors default to 2 as in the journal
    article. Use 1/3 for both to match the preprint (arXiv:2108.05355).
    destroy_fraction and step_fraction control destruction relative
    to launch mass and the timestep for exchange. launch_inner and
    launch_outer bound the injection annulus in units of the source radius.
    """

    mdot: float
    velocity: float
    mass: float
    temperature: float
    f_turb: float = .1
    f_mix: float = 2.
    f_cool: float = 2.
    c_drag: float = .5
    destroy_fraction: float = .01
    step_fraction: float = .1
    launch_inner: float = 1.
    launch_outer: float = 4/3

    def __post_init__(self):
        if not 0 < self.launch_inner < self.launch_outer or not isfinite(self.launch_outer):
            raise ValueError("Require finite radii with 0 < launch_inner < launch_outer")
        for name in ("mdot", "velocity", "f_turb", "f_mix", "f_cool", "c_drag"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        for name in ("mass", "temperature"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("destroy_fraction", "step_fraction"):
            if not 0 < getattr(self, name) <= .5:
                raise ValueError(f"{name} must be in (0, 0.5]")


class Rates(NamedTuple):
    """Gross mass rates and signed force on clouds, followed by local diagnostics."""

    grow: jax.Array
    loss: jax.Array
    drag: jax.Array
    radius: jax.Array
    chi: jax.Array
    xi: jax.Array
    tcc: jax.Array
    tcool: jax.Array


def rates(q, C, model, cooling):
    """Evaluate shell totals from hot primitives and cold shell integrals.

    q contains density, velocity, pressure and wind fraction. C contains
    mass, momentum, energy, wind mass and effective cloud count. Each shell
    represents identical spheres of current mass M/N. Exchange requires
    hotter ambient gas and nonzero slip. Absent clouds have zero radius
    and contrast. Inactive processes have infinite characteristic times.
    """
    rho, v, pressure = q[:, :3].T
    M, momentum, _, _, N = C.T
    present = (M > 0) & (N > 0) & (pressure > 0) & (rho > 0)
    # Use finite placeholder geometry for empty shells.
    mass = jnp.where(present, M, 1.) / jnp.where(present, N, 1.)
    rho_cl = jnp.where(present, pressure/model.temperature, 1.)
    chi = rho_cl / jnp.where(present, rho, 1.)
    root_chi = jnp.sqrt(chi)
    radius = jnp.cbrt((3/(4*jnp.pi))*mass/rho_cl)
    active = present & (chi > 1.+TEMPERATURE_RTOL)
    slip = jnp.where(active, v - momentum/jnp.where(present, M, 1.), 0.)
    speed = jnp.abs(slip)
    crossing = speed/radius
    tcc = jnp.where(speed > 0., root_chi/jnp.where(speed > 0., crossing, 1.), jnp.inf)
    drag = (3/8)*model.c_drag*M*slip*crossing/chi  # Eq. 21, N pi r_cl^2

    # Eq. 29 uses Tmix = sqrt(T_hot T_cl) at the common pressure.
    # The internal-energy cooling time (Eq. 16) has rho_mix/Tmix = rho/T_cl.
    inv_cool = jnp.zeros_like(speed)
    if cooling is not None:
        Tmix = model.temperature*root_chi
        inv_cool = jnp.where(active & (Tmix > cooling.cutoff*(1.+TEMPERATURE_RTOL)),
                             (GAMMA-1)*rho*cooling.rate_at(Tmix)/model.temperature, 0.)
    tcool = jnp.where(inv_cool > 0., 1./jnp.where(inv_cool > 0., inv_cool, 1.), jnp.inf)
    inv_mix = model.f_turb*crossing
    xi = jnp.where(inv_mix > 0., inv_cool/jnp.where(inv_mix > 0., inv_mix, 1.), 0.)

    # Eqs. 33, 35. Evaluate inv_mix * xi^alpha as
    # inv_mix^(1-alpha) * inv_cool^alpha to keep the zero-slip limit regular.
    slow = jnp.sqrt(inv_mix)*jnp.sqrt(inv_cool)
    fast = jnp.sqrt(inv_mix)*jnp.sqrt(slow)
    grow = 3*model.f_cool*M/root_chi * jnp.where(inv_cool < inv_mix, slow, fast)
    loss = 3*model.f_mix*M/root_chi * inv_mix
    return Rates(grow, loss, drag, jnp.where(present, radius, 0.),
                 jnp.where(present, chi, 0.), xi, tcc, tcool)
