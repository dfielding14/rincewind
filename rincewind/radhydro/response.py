"""Layer volumes with finite adjustment to the ambient pressure.

For each layer the passive heat record is gamma times thermal plus
isotropic turbulent energy. The stream total instead includes the
physical energies and P_external V. Their difference vanishes only
at pressure balance. For the work during adjustment of complementary
volumes, see compression.py.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import cloud_internal
from ..physics import GAMMA
from . import buoyancy, matter, occupied

BETA = (GAMMA-1.)/GAMMA


def volume(C, weights, pressure):
    """Equilibrium volume at launch [cm³ or cm³/s]."""
    heat = matter.layers(C[..., 5:], weights)[..., -1]
    return BETA*heat/pressure[:, None]


def density(mass, volumes, skin):
    """Bulk and participating cloud densities from independent layer volumes."""
    total = volumes.sum(-1)
    bulk = mass/jnp.where(total>0., total, 1.)
    face = bulk if skin is None else mass*skin[-1]/jnp.where(total>0., volumes[..., -1], 1.)
    return bulk, face


def _force(g, U, V, pressure=None):
    """Use a pressure continuous between cell centers to integrate jumps."""
    if pressure is not None:
        return -V.sum(-1)*jnp.diff(occupied.face_pressure(g, pressure))/jnp.diff(g.edge)
    P = buoyancy.pressure(g, U)
    slopes = jnp.diff(P)/jnp.diff(g.center)
    left, right = jnp.r_[slopes[0], slopes], jnp.r_[slopes, slopes[-1]]
    w = (g.center-g.edge[:-1])/jnp.diff(g.edge)
    return -V.sum(-1)*(w*left+(1.-w)*right)


def limit(g, U, C, V):
    """Time for a pressure impulse to move either phase across a cell."""
    force = _force(g, U, V)
    cold = jnp.abs(force)/jnp.where(C[..., 0]>0., C[..., 0], 1.)
    hot = jnp.abs(force.sum(0))/U[:, 0]
    peak = jnp.maximum(hot, cold.max(0))/jnp.diff(g.edge)
    return 1./jnp.sqrt(peak.max())


def kick(g, U, C, V, dt, *, pressure=None):
    """Pressure-gradient impulse on the actual displaced volume."""
    dp = dt*_force(g, U, V, pressure)
    return U.at[:, 1].add(-dp.sum(0)), C.at[..., 1].add(dp)


def work(g, U, C, V, weights, displaced=False):
    """Restore P_external V after transport, recoil or a pressure change.

    Actual layer energy advects independently. Solving the linear
    pressure equation also pays for a cloud crossing a pressure jump.
    """
    layer = matter.layers(C[..., 5:], weights)[..., -1]/GAMMA
    cost = matter.enthalpy(g, C)-layer.sum(-1)
    total = V.sum(-1)
    factor = (GAMMA-1.)/g.volume
    load = 1.-total.sum(0)/g.volume if displaced else 1.+factor*total.sum(0)
    P = (buoyancy.pressure(g, U)+factor*cost.sum(0))/load
    change = P*total-cost
    return U.at[:, 2].add(-change.sum(0)), C.at[..., 2].add(change)


class Relaxation(NamedTuple):
    fraction: jax.Array   # dt/(dt + gamma tau), wind 0 (dilute) or 1 (displaced)
    work: jax.Array       # P_external V/M at the start of the step [erg/g]
    support: jax.Array | None  # initial turbulent energy [erg/g]


def impedance(ratio, xp=jnp):
    """Lag correction for an imposed surface pressure on a monatomic gas.

    The argument is P_cloud/P_external. Shock compression retains a
    finite speed as P_cloud falls to zero. Expansion approaches 3 c_c
    for a uniform sphere with response=1/3.
    """
    x = xp.maximum(1., ratio)
    t = x**(-.2)
    rare = xp.sqrt(x)*(1.+t+t**2+t**3+t**4)/5.
    return xp.where(ratio <= 1., xp.sqrt((4.+ratio)/5.), rare)


def duration(model, a, extra, pressure):
    """Cloud adjustment time, optionally with a separate exposed layer."""
    weights = model.layers
    M = a.mass
    V = extra.cloud_V
    N = extra.cold[..., 4:5]
    radii = jnp.cbrt(.75/jnp.pi*jnp.cumsum(V, -1)/jnp.where(N>0., N, 1.))
    energy = matter.layers(extra.cold[..., 5:], weights)[..., -1]/GAMMA
    mass = matter.streams(M[:, 1:], weights)
    pv = V*pressure[:, None]
    inv_speed = jnp.sqrt(mass/(GAMMA*jnp.where(pv>0., pv, 1.)))
    sound = jnp.sum(jnp.diff(radii, axis=-1, prepend=0.)*inv_speed, -1, keepdims=True)
    total = pv.sum(-1, keepdims=True)
    ratio = (GAMMA-1.)*energy.sum(-1, keepdims=True)/jnp.where(total>0., total, 1.)
    lag = model.response*sound*impedance(ratio)
    if model.beam is not None and model.beam.surface_response:
        # A thin layer can expand from its outer face before sound has
        # crossed the core. Its own 3 V/A replaces the full radius.
        size = radii[..., -1]*pv[..., -1]/jnp.where(total[..., 0] > 0., total[..., 0], 1.)
        outside = pv[..., -1]
        stress = (GAMMA-1.)*energy[..., -1]/jnp.where(outside > 0., outside, 1.)
        local = model.response*size*inv_speed[..., -1]*impedance(stress)
        active = model.beam.active(len(V))[:, None] > 0.
        local = jnp.where(active, local, lag[..., 0])
        lag = jnp.broadcast_to(lag, V.shape).at[..., -1].set(local)
    return lag


def prepare(model, a, extra, dt, pressure):
    """Freeze the mechanical times in the first-order implicit update."""
    M = a.mass
    mass = matter.streams(M[:, 1:], model.layers)
    lag = duration(model, a, extra, pressure)
    fraction = dt/(GAMMA*lag+dt)
    fraction = jnp.where(mass>0., fraction, 0.)
    cold = matter.flatten(fraction)
    fraction = jnp.column_stack((jnp.zeros(len(M)), cold))
    work = pressure[:, None]/a.density
    support = None
    available = a.heat.at[:, 1:].divide(GAMMA) + M*fraction*work
    if extra.cloud_K is not None:
        kinetic = jnp.column_stack((jnp.zeros(len(M)), matter.flatten(extra.cloud_K)))
        available += kinetic
        support = (kinetic/jnp.where(M>0., M, 1.)).ravel()
    return Relaxation(fraction.ravel(), work.ravel(), support), available


def target(rate, thermal):
    """Required energy and log-temperature derivative [erg/g], volume ratio."""
    f, w, k = rate
    a = (GAMMA-1.)*f
    ratio = (1.-f) + a*thermal/w
    capacity = (1.+a)*thermal
    if k is None:
        return capacity, capacity, ratio
    # K V^(gamma-1) is conserved during cooling and mechanical response.
    ratio = cloud_internal.equilibrium(ratio, (a*k/w)**(1./GAMMA))
    after = k*jnp.where(ratio>0., ratio, 1.)**(1.-GAMMA)
    denom = 1.+(GAMMA-1.)*a*after/(w*jnp.where(ratio>0., ratio, 1.))
    return (1.+a)*(thermal+after), capacity/denom, ratio


def _load(rate, mass):
    """Extra heat capacity of the diffuse reservoir due to exterior work."""
    pv = rate.work.reshape(mass.shape)*mass
    return (GAMMA-1.)*pv[:, 1:].sum(1)/pv[:, 0]


def _bath(rate, a, hot):
    """Pay V_old dP before adjustment at the end-of-step exterior pressure."""
    w = rate.work.reshape(a.mass.shape)
    thermal = a.pressure[:, 0]/a.density[:, 0]
    ratio = ((GAMMA-1.)*hot+jnp.maximum(w[:, 0]-thermal, 0.))/w[:, 0]
    change = ((GAMMA-1.)*hot-thermal)/w[:, 0]
    price = change[:, None]*w
    return rate._replace(work=(ratio[:, None]*w).ravel()), price


def trial(rate, a, thermal):
    """Couple the cloud density and the hot heat equation within each sweep."""
    hot = thermal.reshape(a.mass.shape)[:, 0]
    current, price = _bath(rate, a, hot)
    heat, capacity, ratio = target(current, thermal)
    heat -= rate.fraction*price.ravel()
    load = _load(rate, a.mass)
    step = a.mass.shape[1]
    heat = heat.at[::step].add(load*price[:, 0]/(GAMMA-1.))
    capacity = capacity.at[::step].multiply(1.+load)
    return heat, capacity, ratio


def deposit(rate, a, extra, model, available, minimum, floors):
    """Invert the same response law after photon recoil, binding and heat."""
    from .medium import record

    m = a.mass
    safe = jnp.where(m>0., m, 1.)
    load = _load(rate, m)
    hot = (available[:, 0]+load*a.heat[:, 0])/(1.+load)
    boost = jnp.where(floors[0]>0., jnp.maximum(minimum[:, 0]-hot, 0.), 0.)
    rate, price = _bath(rate, a, (hot+boost)/m[:, 0])
    transfer = price*m
    transfer = transfer.at[:, 0].set(-transfer[:, 1:].sum(1))
    f = rate.fraction.reshape(m.shape)
    available = (available+f*transfer).at[:, 0].set(hot+boost)
    threshold = minimum.at[:, 1:].divide(GAMMA)/safe
    required = target(rate, threshold.ravel())[0].reshape(m.shape)*m
    cost = jnp.where(floors>0., jnp.maximum(required-available, 0.), 0.)
    factor = (GAMMA-1.)*f
    energy = (available+cost)/(1.+factor)
    ratio = (1.-f)+factor*energy/(safe*rate.work.reshape(m.shape))
    scale = matter.streams(ratio[:, 1:], model.layers)
    extra = extra._replace(cloud_V=extra.cloud_V*scale)
    H = energy.at[:, 1:].multiply(GAMMA)
    thermal = H
    if rate.support is not None:
        K = extra.cloud_K*jnp.where(scale>0., scale, 1.)**(1.-GAMMA)
        extra = record(extra, internal_work=K-extra.cloud_K)._replace(cloud_K=K)
        thermal = H.at[:, 1:].add(-GAMMA*matter.flatten(K))
    cost = cost.at[:, 0].add((1.+load)*boost)
    return extra, cost, H, thermal, abs(ratio-1.), transfer
