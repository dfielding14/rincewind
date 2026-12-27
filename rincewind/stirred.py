"""Couple the turbulent energy reservoir to the dimensionless wind solver."""

from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np

from . import cascade, radial
from .physics import GAMMA, potential


Grid = namedtuple("Grid", "edge center volume area phi")


def grid(x, gravity, geometry):
    r = radial.centers(x, geometry)
    area = 4*jnp.pi*x**2 if geometry is None else geometry.area(x, jnp)
    return Grid(x, r, radial.volumes(x, geometry), area, potential(r, *gravity))


def initial(state, src, model, mdot, pdot, power, clouds):
    """Append K, K L, work, drag heat, optional wake terms and limiter heat."""
    free = max(0., power-.5*pdot**2/mdot) if mdot else 0.
    drive = (model.fraction*free/mdot)*src[:, 0] if mdot else src[:, 0]
    src = jnp.column_stack((src, cascade.inject(drive, model.length)))
    columns = 5 if clouds is None else 7
    return state._replace(U=jnp.pad(state.U, ((0, 0), (0, columns))), out=jnp.zeros(6)), src


def thermal(U, model):
    """Gas for temperature-dependent processes. Hydro uses all of U[:, 2]."""
    if isinstance(model, cascade.Cascade):
        return U.at[:, 2].add(-U[:, 4])
    return U


def shell_options(U, x, model, geometry):
    """The mesh and budget cuts use total stress for waves and thermal pressure for T."""
    if isinstance(model, cascade.Cascade):
        return dict(pturb=(GAMMA-1.)*U[:, 4]/radial.volumes(x, geometry))
    return {}


def advect(U, mid, final, x, trial, xn, src, F, G, gravity, geometry, reservoir, model):
    """Use the integrated ALE mass transfers F, G from the two gas stages."""
    g, h = grid(x, gravity, geometry), grid(trial, gravity, geometry)
    end = grid(xn, gravity, geometry)
    opts = dict(faces=True, reservoir=reservoir is not None)
    KL = U[:, 4:6]+.5*src[:, 4:6]
    a, left, w = cascade.advect(g, U, KL, F[:, 0], 1., h.volume, **opts)
    # Added mass dilutes specific k without compressing the eddies.
    original = (g, U, KL)
    b, right, z = cascade.advect(h, mid, a, G[:, 0], 1., end.volume,
                                  original, added_mass=src[:, 0], **opts)
    b, loss = cascade.pressure_limit((g, U, U[:, 4:6]), (end, final, b+.5*src[:, 4:6]),
                                     jnp.where(src[:, 4] > 0., model.fraction, 0.))
    state = jnp.column_stack((final, b, U[:, 6]+.5*(w+z), U[:, 7:]))
    return state.at[:, -1].add(loss), .5*(left+right)


def mix(U, x, dt, gravity, model, geometry):
    """Dissipate into heat and carry heat plus K in the gas energy flux."""
    g = grid(x, gravity, geometry)
    mass, mom, energy, _ = U[:, :4].T
    heat = energy - mass*g.phi - .5*mom**2/mass - U[:, 4]
    gas, KL, H, lost = cascade.step(model, g, U, U[:, 4:6], dt)
    gas = gas.at[:, 4:6].set(KL).at[:, 7].add(lost)
    return gas, (lost-jnp.diff(H[:, 0]))/heat, H.sum(axis=1)


_powers = jax.jit(cascade.powers, static_argnames=("model",))


def snapshot(state, q, model, drive, gravity, geometry):
    """Keep q thermal. Report K, outer scale, pressure, dispersion and budgets."""
    U = state.U
    K = U[:, 4]
    k = K/U[:, 0]
    length = U[:, 5]/np.where(K > 0., K, 1.)
    pressure = (GAMMA-1)*q[:, 0]*k
    gas = q.copy()
    gas[:, 2] -= pressure
    wakes, dropout = (0., 0.) if U.shape[1] == 9 else U[:, 8:10].sum(axis=0)
    face = {}
    if model.mixing:
        face = jax.device_get(_powers(model, grid(state.x, gravity, geometry), U, U[:, 4:6]))
    return dict(**face, q=gas, pressure_total=q[:, 2], turbulent_pressure=pressure,
                turbulent_energy=K, turbulent_length=length, sigma=np.sqrt(2.*k/3.),
                turbulent_mach2=2.*k*gas[:, 0]/(GAMMA*gas[:, 2]),
                turbulent_diffusivity=model.mixing*length*np.sqrt(2.*k),
                turbulent_outward=state.out[4], turbulent_injected=state.t*drive,
                turbulent_work=U[:, 6].sum(), turbulent_dissipated=U[:, 7].sum(),
                turbulent_wakes=wakes, turbulent_dropout=dropout, turbulent_limited=U[:, -1].sum())
