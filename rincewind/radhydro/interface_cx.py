"""Charge exchange of returning diffuse oxygen with atomic H in cloud skins."""

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.special import erf
import numpy as np

from .. import cascade
from ..radiation.atoms import EV, K_B, M_H
from . import charge, cx_beam, matter
from .tables import checked


@dataclass(frozen=True)
class InterfaceCX:
    """Single-electron captures from H by O with charge q=6,7,8.

    Supply speed knots [cm/s], sigma[v,q] [cm²], photons[v,q,line]
    per capture, energy[line] [eV] and bolometric cascade[v,q] [eV
    per capture]. The order of the lines is up to the caller. Column
    caps the total gas-phase H traversed per encounter [cm⁻²]. Area
    multiplies the surfaces of the equivalent spherical clouds.
    """

    speed: object
    sigma: object
    photons: object
    energy: object
    cascade: object
    column: float
    area: float = 1.


class Table(NamedTuple):
    oxygen: np.ndarray
    mass: float
    logv: np.ndarray
    cross: np.ndarray     # sigma, sigma × cascade [erg], sigma × line yields
    groups: np.ndarray    # fraction of each line assigned to each group
    energy: np.ndarray    # line energy [erg], including out-of-band lines
    defect: np.ndarray    # net release of stored energy per capture [erg]
    column: float
    area: float


def setup(model, net):
    """Validate and tabulate partial cross sections on the photon grid."""
    oxygen = np.flatnonzero(net.members.sum(0) == 9)
    if not len(oxygen) or net.nuclei[oxygen[0]] <= 0. or net.atomic_weight is None:
        raise ValueError("InterfaceCX needs oxygen in the plasma with a positive abundance")
    idx = np.flatnonzero(net.element == oxygen[0])
    speed = np.asarray(model.speed, float)
    energy = np.asarray(model.energy, float)
    if (speed.ndim != 1 or not speed.size or not np.all(np.isfinite(speed) & (speed > 0.))
            or not np.all(np.diff(np.log(speed)) > 0.)):
        raise ValueError("Supply positive increasing CX speeds in cm/s")
    if energy.ndim != 1 or not np.all((energy > 0.) & np.isfinite(energy)):
        raise ValueError("Supply positive finite CX line energies in eV")
    if not (0. <= model.area < np.inf and 0. <= model.column < np.inf):
        raise ValueError("CX area and penetration column must be finite and nonnegative")
    shape = (len(speed), 3)
    sigma = checked(model.sigma, shape, "CX cross sections")
    photons = checked(model.photons, (*shape, len(energy)), "photons per CX capture")
    loss = checked(model.cascade, shape, "bolometric CX energy per capture")
    if np.any(photons @ energy > loss*(1.+1.e-12)):
        raise ValueError("CX line energies exceed the bolometric cascade")
    # Linear splitting preserves both count and energy between group
    # centers. Lines beyond those centers escape without transport.
    groups = np.stack([np.interp(EV*energy, net.photon, row, left=0., right=0.)
                       for row in np.eye(len(net.photon))], axis=-1)
    cross = sigma[..., None]*np.concatenate((np.ones((*shape, 1)), EV*loss[..., None], photons), -1)
    defect = np.diff(net.binding[idx[5:]])/net.weight[idx[0]]-net.binding[1]/net.weight[1]
    return Table(idx, M_H*net.atomic_weight[oxygen[0]], np.log(speed), cross,
                 groups, EV*energy, defect, float(model.column), float(model.area))


def interpolate(table, speed):
    """Interpolate partial cross sections in log speed, holding endpoints."""
    knots, cross = table.logv, table.cross
    if len(knots) == 1:
        return jnp.broadcast_to(cross[0], (*speed.shape, *cross.shape[1:]))
    v = jnp.log(speed)
    i = jnp.clip(jnp.searchsorted(knots, v)-1, 0, len(knots)-2)
    f = jnp.clip((v-knots[i])/(knots[i+1]-knots[i]), 0., 1.)[..., None, None]
    return (1.-f)*cross[i]+f*cross[i+1]


def mean_speed(slip, variance):
    """Mean magnitude of a shifted isotropic Gaussian velocity [cm/s]."""
    s = jnp.sqrt(variance)
    u = abs(slip)/jnp.where(s > 0., s, 1.)
    ratio = erf(u/jnp.sqrt(2.))/jnp.where(u > 0., u, 1.)
    root = jnp.sqrt(2./jnp.pi)
    mean = s*(root*jnp.exp(-.5*u*u)+(1.+u*u)*jnp.where(u > 0., ratio, root))
    return jnp.where(s > 0., mean, abs(slip))


def geometry(table, net, layers, a, extra, y, T):
    """Mean speed, neutral column and returning mass-equivalent flux."""
    L = len(layers)
    radius = matter.cloud_volumes(a, extra, layers)[1].T
    area = table.area*4.*jnp.pi*radius**2*extra.cold[..., 4].T
    variance = K_B*T/table.mass + (2./3.)*cascade.energy(extra.KL)/a.mass[:, 0]
    speed = mean_speed(a.velocity[:, :1]-a.velocity[:, L::L], variance[:, None])
    incident = a.density[:, :1]*speed*area/4.
    flux = jnp.maximum(0., incident-extra.cx_growth)
    skin = y.reshape(*a.mass.shape, -1)[:, L::L]
    H = skin @ net.members[:, 0]  # all gas-phase H nuclei, including both in H₂
    # The inventory per exposed surface limits the effective path. A
    # larger area at fixed mass therefore thins the available skin.
    inventory = net.weight[0]*a.mass[:, L::L]/jnp.where(area > 0., area, jnp.inf)
    depth = jnp.minimum(inventory, table.column/jnp.where(H > 0., H, 1.))
    return speed, depth*skin[..., 0], flux


# The last rates and cumulative inventory share a final quantity axis.
CAPTURES = slice(0, 3)
POWER, UNRESOLVED = 3, 4
LINES = slice(5, None)


def budget(table, values):
    """Counts and energies, or their rates if given the last source step."""
    return dict(cx_captures=values[..., CAPTURES], cx_photons=values[..., LINES],
                cx_radiated=values[..., POWER], cx_unresolved=values[..., UNRESOLVED],
                cx_heat=values[..., CAPTURES] @ np.asarray(table.defect)-values[..., POWER])


def spectrum(table, rates):
    """Resolved photons per shell and group [s⁻¹]."""
    return rates[..., LINES].sum(1) @ table.groups


def electrons(layers, mass, rates):
    """Free-electron transfer rate by phase under local charge neutrality."""
    count = rates[..., CAPTURES].sum(-1)
    L = len(layers)
    return jnp.zeros_like(mass).at[:, 0].set(-count.sum(1)).at[:, L::L].set(count)


class Sweep(NamedTuple):
    oxygen: object
    photo: tuple
    hydrogen: tuple
    geometry: object
    rates: object
    active: object


def source(p, layers, a, extra, dt, x0, y, ne, T, at, other, survive, light):
    """Return the new oxygen states and a source for this radiation sweep.

    Use the previous sweep's photon flux for oxygen. The implicit
    oxygen population and all emitted photons then use *identical*
    capture counts. Check the new photoionization dose in finish().
    """
    table, net = p.medium.interface_cx, p.plasma
    n = a.mass.shape[1]
    idx = table.oxygen
    speed, column, flux = geometry(table, net, layers, a, extra, y, T[::n])
    data = interpolate(table, speed)
    sigma = data[..., 0]
    returns = cx_beam.passage(column[..., None]*sigma)
    encounters = dt*flux/a.mass[:, :1]
    total = jnp.sum(encounters[..., None, None]*returns, axis=1)

    up = ne[:, None]*charge.linear(net.impact, at)
    down = ne[:, None]*charge.linear(net.alpha, at)
    if other is not None:
        up, down = up+other[0], down+other[1]
    photo = (light[::n] @ (net.sigma[idx]-net.double[idx]).T,
             light[::n] @ net.double[idx].T)
    old = x0[::n, idx]
    sink = jnp.zeros_like(old) if survive is None else 1./survive[::n, idx]-1.
    oxygen = cx_beam.population(old, dt*(up[::n, idx]+photo[0]), dt*down[::n, idx],
                                dt*photo[1], total, sink)

    incident = flux[..., None]*(oxygen[:, None, 5:]*net.weight[idx[0]])
    events = jnp.sum(cx_beam.captures(returns)*incident[..., None, :], axis=-1)
    yield_ = data[..., 1:]/jnp.where(sigma > 0., sigma, 1.)[..., None]
    cascade_light = jnp.sum(events[..., None]*yield_, axis=-2)
    power, lines = cascade_light[..., :1], cascade_light[..., 1:]
    missing = jnp.maximum(0., power-(lines @ (table.groups @ net.photon))[..., None])
    rates = jnp.concatenate((events, power, missing, lines), axis=-1)
    active = (flux > 0.) & (table.column > 0.) & jnp.any(sigma > 0., axis=-1)
    return Sweep(oxygen, photo, (up[:, 0], down[:, 1]),
                 jnp.stack((speed, column, flux), axis=-1), rates, active)


def _donors(dt, count, up, down, survive, pair, x0, y, z, tol):
    """Response of the implicit H balance to captures per reference H nucleus."""
    s0, s1 = (1., 1.) if survive is None else (survive[:, 0], survive[:, 1])
    denominator = 1.+dt*(up*s0+down*s1)
    if pair is not None:
        # H-free grains imply s0 = s1 = 1. Eliminate the paired
        # fraction using x₂(end) = keep*x₂(start) + a*x_HI(end).
        form, breakup = pair
        keep = 1./(1.+dt*breakup)
        a = dt*form*keep
        denominator += a*(1.+dt*down)
    shift = count/denominator
    base, trial = z[:, 0], y[:, 0]
    neutral = base-shift*s0
    # Near exhaustion, a relative test on base - shift*s0 can ask for
    # more precision than the operands have. Retain the trial neutral
    # fraction whenever it closes that equation to roundoff.
    close = (shift > 0.) & (abs(neutral-trial) <= 4.*jnp.finfo(z.dtype).eps*base)
    neutral = jnp.where(close, trial, neutral)
    # In a strongly depleted skin, the map H I -> captures -> H I
    # can oscillate. Freeze captures *per donor* for a positive next
    # guess. Accept only the unmodified common O/H event count.
    predict = (shift*s0 > .5*trial) & (abs(neutral-trial) > tol*trial)
    predict |= neutral < 0.
    scale = base/jnp.maximum(trial+shift*s0, 1.e-100)
    neutral = jnp.where(predict, trial*scale, neutral)
    shift = jnp.where(predict, shift*scale, shift)
    if pair is not None:
        # Use the positive H₂ equation even when donors are nearly exhausted.
        paired = keep*x0[:, -1]+a*neutral
        z = z.at[:, -1].set(jnp.where(count > 0., paired, z[:, -1]))
        shift *= 1.+a
    z = z.at[:, 0].set(neutral).at[:, 1].add(shift*s1)
    return z, predict, scale


def finish(p, opt, mass, dt, step, x0, y, z, photo, survive, weight, pair):
    """Apply the same event count to oxygen and skin H. Reject overdrawn donors."""
    idx, layers = p.medium.interface_cx.oxygen, opt.medium.layers
    n = mass.shape[1]
    active = jnp.any(step.active, axis=1)
    oxygen = step.oxygen
    # Account for the lag of the flux AND the change of the absorbing
    # populations. Normalize by gas-phase oxygen even under depletion.
    dose = 0.
    for k in range(2):
        rate = photo[k][::n, idx]
        lag = oxygen*abs(rate-step.photo[k])+rate*abs(oxygen-y[::n, idx])
        dose += (k+1)*lag.sum(-1)
    amount = oxygen.sum(-1)
    dose = dt*dose/jnp.where(amount > 0., amount, 1.)
    error = jnp.max(jnp.where(active, dose, 0.))
    z = z.at[::n, idx].set(jnp.where(active[:, None], oxygen, z[::n, idx]))

    moved = electrons(layers, mass, step.rates).ravel()
    nuclei = jnp.where(mass.ravel() > 0., mass.ravel(), 1.)*p.plasma.weight[0]
    count = dt*jnp.maximum(moved, 0.)/nuclei
    up, down = step.hydrogen
    z, predict, scale = _donors(dt, count, up+photo[0][:, 0], down, survive, pair,
                                x0, y, z, opt.field_tol)
    moved = jnp.where(predict, moved*scale, moved)

    # Trace H I can control an optically thick column. Resolve its
    # relative change even when the usual ion fraction tolerance passes.
    L = len(layers)
    change = abs(z[:, 0]-y[:, 0])/jnp.maximum(z[:, 0]+y[:, 0], 1.e-30)
    skin = (weight*change).reshape(mass.shape)[:, L::L]
    error = jnp.maximum(error, jnp.max(jnp.where(step.active, skin, 0.)))
    error = jnp.where(jnp.any(predict), 1., error)
    return z, moved, error


def record(p, extra, step, dt, old, number):
    """Last rates, integrated yields and fractional oxygen change in dt."""
    rates, geometry = step
    total = extra.cx_total+dt*rates.sum((0, 1))
    extra = extra._replace(cx_rate=rates, cx_geometry=geometry, cx_total=total)
    idx = p.medium.interface_cx.oxygen
    supplied = old[:, 0, idx].sum(-1)
    # Limit changes of a trace element when exchange is important. A
    # balanced rapid cycle can supply many photons with little change.
    events = dt*rates[..., CAPTURES].sum((1, 2))/p.plasma.weight[idx[0]]
    delta = abs(number[:, 0, idx]-old[:, 0, idx]).max(-1)
    change = jnp.minimum(delta, events)/jnp.where(supplied > 0., supplied, 1.)
    return extra, change
