"""Couple the turbulent energy reservoir to the dimensionless wind solver."""

from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np

from . import cascade, flux_memory, radial
from .physics import GAMMA, potential


Grid = namedtuple("Grid", "edge center volume area phi")


def grid(x, gravity, geometry):
    r = radial.centers(x, geometry)
    area = 4*jnp.pi*x**2 if geometry is None else geometry.area(x, jnp)
    return Grid(x, r, radial.volumes(x, geometry), area, potential(r, *gravity))


def initial(state, src, model, mdot, pdot, power, clouds):
    """Append (K, K L) pairs, work, drag heat, optional wake terms and limiter heat."""
    free = max(0., power-.5*pdot**2/mdot) if mdot else 0.
    drive = (model.fraction*free/mdot)*src[:, 0] if mdot else src[:, 0]
    src = jnp.column_stack((src, cascade.inject(drive, model.length, separate=model.separate_wakes)))
    columns = model.width + model.flux_width + (3 if clouds is None else 5)
    if model.ejecta_drag:
        columns += 1
    return state._replace(U=jnp.pad(state.U, ((0, 0), (0, columns))), out=jnp.zeros(6)), src


def eddies(U, model):
    """Turbulent energy and length moments, excluding cumulative budgets."""
    return U[:, 4:4+model.width] if isinstance(model, cascade.Cascade) else None


def thermal(U, model):
    """Gas for temperature-dependent processes. Hydro uses all of U[:, 2]."""
    KL = eddies(U, model)
    return U if KL is None else U.at[:, 2].add(-cascade.energy(KL))


def shell_options(U, x, model, geometry):
    """The mesh and budget cuts use total stress for waves and thermal pressure for T."""
    KL = eddies(U, model)
    return {} if KL is None else dict(pturb=(GAMMA-1.)*cascade.energy(KL)/radial.volumes(x, geometry))


def advect(U, mid, final, x, trial, xn, src, F, G, gravity, geometry, reservoir, model):
    """Use the integrated ALE mass transfers F, G from the two gas stages."""
    g, h = grid(x, gravity, geometry), grid(trial, gravity, geometry)
    end = grid(xn, gravity, geometry)
    opts = dict(faces=True, reservoir=reservoir is not None)
    start = 4+model.width
    work = start+model.flux_width
    before = eddies(U, model)
    drive = .5*src[:, 4:start]
    KL = before+drive
    a, left, w = cascade.advect(g, U, KL, F[:, 0], 1., h.volume, **opts)
    # Added mass dilutes specific k without compressing the eddies.
    original = (g, U, KL)
    b, right, z = cascade.advect(h, mid, a, G[:, 0], 1., end.volume,
                                  original, added_mass=src[:, 0], **opts)
    if model.ejecta_drag:
        b, drag_heat = cascade.mix_ejecta(model, b, U[:, 0], final[:, 0], src[:, 0])
    advected = b
    b, loss = cascade.pressure_limit((g, U, before), (end, final, b+drive),
                                     jnp.where(src[:, 4] > 0., model.fraction, 0.))
    J = U[:, start:work]
    if model.flux_memory:
        J = flux_memory.advect(J, U[:, 0], mid[:, 0], F[:, 0], G[:, 0], src[:, 0])
        if model.ejecta_drag:
            J = flux_memory.pressure_limit(J, advected, drag_heat)
        J = flux_memory.pressure_limit(J, b, loss)
    state = jnp.column_stack((final, b, J, U[:, work]+.5*(w+z), U[:, work+1:]))
    if model.ejecta_drag:
        state = state.at[:, work+1:work+3].add(drag_heat[:, None])
    return state.at[:, -1].add(loss), .5*(left+right)


def mix(U, x, dt, gravity, model, geometry):
    """Dissipate into heat and carry heat plus K in the gas energy flux."""
    g = grid(x, gravity, geometry)
    mass, mom, energy, _ = U[:, :4].T
    KL = eddies(U, model)
    heat = energy - mass*g.phi - .5*mom**2/mass - cascade.energy(KL)
    start = 4+model.width
    work = start+model.flux_width
    if model.flux_memory:
        gas, KL, J, H, lost = flux_memory.step(model, g, U, KL, U[:, start:work], dt)
        gas = gas.at[:, start:work].set(J)
    else:
        gas, KL, H, lost = cascade.step(model, g, U, KL, dt)
    gas = gas.at[:, 4:start].set(KL).at[:, work+1].add(lost)
    return gas, (lost-jnp.diff(H[:, 0]))/heat, H.sum(axis=1)


_powers = jax.jit(cascade.powers, static_argnames=("model",))
_relaxed = jax.jit(flux_memory.powers, static_argnames=("model",))


def snapshot(state, q, model, drive, gravity, geometry):
    """Keep q thermal. Report K, outer scale, pressure, dispersion and budgets."""
    U = state.U
    KL = eddies(U, model)
    K, moment = cascade.total(KL).T
    k = K/U[:, 0]
    length = moment/np.where(K > 0., K, 1.)
    pressure = (GAMMA-1)*q[:, 0]*k
    gas = q.copy()
    gas[:, 2] -= pressure
    start = 4+model.width
    work = start+model.flux_width
    wakes, dropout = U[:, -3:-1].sum(axis=0) if U.shape[1] >= work+5 else (0., 0.)
    extra = {}
    if model.flux_memory:
        extra = jax.device_get(_relaxed(model, grid(state.x, gravity, geometry), U, KL, U[:, start:work]))
    elif model.mixing:
        extra = jax.device_get(_powers(model, grid(state.x, gravity, geometry), U, KL))
    if model.ejecta_drag:
        extra["turbulent_ejecta_drag"] = U[:, work+2].sum()
    if model.separate_wakes:
        for i, name in enumerate(("stellar", "wake")):
            energy, moment = KL[:, 2*i:2*i+2].T
            extra[name+"_turbulent_energy"] = energy
            extra[name+"_turbulent_length"] = moment/np.where(energy > 0., energy, 1.)
    return dict(**extra, q=gas, pressure_total=q[:, 2], turbulent_pressure=pressure,
                turbulent_energy=K, turbulent_length=length, sigma=np.sqrt(2.*k/3.),
                turbulent_mach2=2.*k*gas[:, 0]/(GAMMA*gas[:, 2]),
                turbulent_diffusivity=model.mixing*length*np.sqrt(2.*k),
                turbulent_outward=state.out[4], turbulent_injected=state.t*drive,
                turbulent_work=U[:, work].sum(), turbulent_dissipated=U[:, work+1].sum(),
                turbulent_wakes=wakes, turbulent_dropout=dropout, turbulent_limited=U[:, -1].sum())
