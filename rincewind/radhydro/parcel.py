"""Follow an optically thin, reacting mixture at fixed pressure and flux."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from .. import dust
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import charge, coupling, exchange

CP = GAMMA/(GAMMA-1.)


class Sample(NamedTuple):
    """Kinetic temperature [K] and ion fractions per element after depletion."""

    temperature: float
    ions: np.ndarray


def _thermal(net, x):
    """Specific thermal enthalpy per kelvin."""
    return CP*K_B*(x @ (net.weight + net.electrons))


def blend(net, hot, cold, *, fraction=None, slip=0.):
    """Mix two donors. Slip is the relative speed thermalized [cm/s].

    With equal mixing efficiencies the cold/hot supply ratio is the
    square root of their hot/cold specific enthalpy ratio.
    """
    Th, xh = hot
    Tc, xc = cold
    xh, xc = np.asarray(xh), np.asarray(xc)
    if not (0. < Tc <= Th < np.inf and np.isfinite(slip)):
        raise ValueError("Expected finite donor temperatures in K and slip in cm/s")
    hh, hc = Th*_thermal(net, xh), Tc*_thermal(net, xc)
    f = 1./(1.+np.sqrt(hh/hc)) if fraction is None else fraction
    if not 0. <= f <= 1.:
        raise ValueError("The fraction supplied by hot gas must be in [0, 1]")
    x = f*xh + (1.-f)*xc
    h = f*hh + (1.-f)*hc + .5*f*(1.-f)*slip**2
    return Sample(float(h/_thermal(net, x)), x), float(f)


def _rhs(y, net, P, light, h0, span, solid):
    """In units of the total integration span, with energies divided by h0."""
    x = y[3:]
    h = h0*jnp.maximum(y[0], 1.e-12)
    T = h/_thermal(net, x)
    rho = CP*P/h
    ne = rho*(x @ net.electrons)
    number = rho*(x*net.weight)
    at = charge.interval(net.logT, T[None])
    ion, auger = charge.photo(net, light)
    up = ne*charge.linear(net.impact, at)[0] + ion
    down = ne*charge.linear(net.alpha, at)[0]
    lost = ne*(number @ charge.linear(net.power, at)[0])
    lost += jnp.sum(coupling.neutral_loss(net, at, number[None], ne[None]))
    if net.exchange is not None:
        gain, loss, emitted = exchange.reactions(net.exchange, number[None], at)
        up += gain[0]
        down += loss[0]
        lost += emitted[0]

    # Terminal transition rates are zero at each element boundary.
    dx = jnp.roll(x*up, 1) + jnp.roll(x*down, -1) + jnp.roll(x*auger, 2)
    dx -= x*(up + down + auger)
    absorbed = (x*net.weight) @ net.sigma @ (net.photon*light)
    escaped = lost/rho
    heat = absorbed - escaped - dx @ net.binding
    if solid is not None:
        model, grains, power = solid
        added, ir = dust.exchange(model, grains, power, light, ne, rho*net.nuclei[0], T)
        absorbed += power.sum()
        escaped += ir
        heat += added
    dE = jnp.stack((heat, absorbed, escaped))/h0
    return span*jnp.concatenate((dE, dx))


_rates = jax.jit(_rhs)
_slopes = jax.jit(jax.jacfwd(_rhs))


def follow(net, pressure, sample, *, target, limit, flux=0., grains=None, tol=1.e-6):
    """Integrate a single pressure-confined parcel until target [K] or limit [s].

    The cold boundary is absorbing. The mixture is transparent and sees a
    constant scalar photon flux [cm⁻² s⁻¹ per group]. A depleted sample
    keeps its initial solid composition. Pass (model, GrainState) per
    gram as grains to include collisional cooling, IR and photoelectric
    heating. This diagnostic has no self-light or dynamical feedback.

    Returns the temperature, density, ions, specific energies [erg/g]
    and a flag 'hit' for reaching target. SciPy's BDF integrator allows
    tiny negative trace fractions. They are retained for budget checks.
    """
    net = jax.device_get(net)
    start, x = sample
    x = np.asarray(x, float)
    flux = np.broadcast_to(flux, net.photon.shape)
    if x.shape != net.weight.shape or np.any(x < 0.) or not np.isfinite(x).all():
        raise ValueError("Expected nonnegative fractions for each charge")
    if (np.any(x @ net.members > 1.+1.e-8) or _thermal(net, x) <= 0. or
            np.any(flux < 0.) or not np.isfinite(flux).all()):
        raise ValueError("Check the gas-phase abundances and radiation field")
    if not (0. < limit < np.inf and 0. < pressure < np.inf and 0. < tol < 1.):
        raise ValueError("Check the integration time, pressure and tolerance")
    lo, hi = 10.**net.logT[[0, -1]]
    if not lo*(1.-1.e-12) <= target < start < hi:
        raise ValueError("Temperatures must lie inside the rate table in cooling order")
    h0 = start*_thermal(net, x)
    solid = None
    if grains is not None:
        model, population = grains
        if (not np.array_equal(model.photon, net.photon)
                or any(np.shape(a) != model.size.shape or not np.isfinite(a).all()
                       or np.min(a) < 0. for a in population)):
            raise ValueError("Use one grain distribution with matching photon bands")
        inventory = x @ net.members + np.asarray(dust.solid(model, net, population))
        if np.max(abs(inventory-1.)) > 1.e-8:
            raise ValueError("Gas and grains must partition the same gram of material")
        power = dust.opacities(model, population).absorption*flux*net.photon
        solid = model, population, power
    args = jax.device_put((net, pressure, flux, h0, limit, solid))

    def rhs(t, y):
        return np.asarray(_rates(y, *args))

    def jac(t, y):
        return np.asarray(_slopes(y, *args))

    def cold(t, y):
        return h0*y[0]-target*_thermal(net, y[3:])

    def top(t, y):
        return h0*y[0]-hi*_thermal(net, y[3:])

    cold.terminal = top.terminal = True
    result = solve_ivp(rhs, [0., 1.], np.r_[1., 0., 0., x], jac=jac, method="BDF",
                       rtol=tol, atol=tol*1.e-4, events=(cold, top))
    if not result.success or len(result.t_events[1]):
        raise ArithmeticError(result.message if not result.success else "Parcel too hot for rate table")
    conserved = x @ net.members
    x = result.y[3:].T
    if x.min() < -tol or np.max(abs(x @ net.members-conserved)) > tol:
        raise ArithmeticError("Charge populations left their physical range. Reduce tol")
    h, absorbed, emitted = h0*result.y[:3]
    return dict(time=limit*result.t, ions=x, temperature=h/_thermal(net, x),
                density=pressure*CP/h, enthalpy=h, binding=x @ net.binding,
                absorbed=absorbed, emitted=emitted, hit=bool(len(result.t_events[0])))
