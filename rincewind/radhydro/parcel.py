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
from .composition import mass_fractions

CP = GAMMA/(GAMMA-1.)


class Sample(NamedTuple):
    """Kinetic temperature [K] and ion gram equivalents per gram of mixture."""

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


def spectrum(net, history, survival=1., *, by_ion=False):
    """Integrate atomic photons per gram and band over a `follow` history.

    Supply a mean survival probability per time interval to count only
    photons emitted before escape. The trapezoidal rule uses the stored
    ion populations and density. With by_ion=True keep a leading ion axis.
    These are emitted photons. Absorption and grain IR are separate.
    """
    net = jax.device_get(net)
    dt = np.diff(history["time"])
    s = np.broadcast_to(survival, dt.shape)
    if not np.all((0. <= s) & (s <= 1.)):
        raise ValueError("Supply a survival probability in [0, 1] per time interval")
    dt = dt*s
    time = .5*(np.r_[0., dt]+np.r_[dt, 0.])
    x = np.maximum(history["ions"], 0.)
    ne = history["density"]*(x @ net.electrons)
    pairs = (time*ne)[:, None]*(x*net.weight)
    # Accumulate on the two adjacent rate knots before summing over bands.
    at = np.interp(np.log10(history["temperature"]), net.logT, np.arange(len(net.logT)))
    i = np.minimum(at.astype(int), len(net.logT)-2)
    w = (at-i)[:, None]
    counts = np.zeros_like(net.power)
    np.add.at(counts, i, (1.-w)*pairs)
    np.add.at(counts, i+1, w*pairs)
    light = np.einsum("ti,tig->ig", counts, net.bands)
    pair = net.exchange
    if pair is not None and (pair.bands_up is not None or pair.bands_down is not None):
        rho = np.asarray(history["density"])
        n = rho[:, None]*(x*net.weight)
        exposure = time/np.where(rho > 0., rho, 1.)
        for ion, events, photons in exchange.channels(pair, n, (i, w[:, 0])):
            np.add.at(light, ion, (exposure @ events)[:, None]*photons)
    return light if by_ion else light.sum(0)


def _erode(xp, net, model, initial, y):
    """The last entries of y are radius lost in units of the initial radius."""
    end = 3+len(net.weight)
    left = xp.maximum(1.-y[..., end:], 0.)
    mass = initial.mass*left**3
    count = xp.where(mass > 0., initial.number, 0.)
    # Atomic reactions conserve nuclei. Add liberated neutral atoms
    # algebraically so the loss of the last grain conserves each element.
    released = (initial.mass-mass) @ model.nuclei
    fraction = released/xp.where(net.nuclei > 0., net.nuclei, 1.)
    neutral = xp.where(net.electrons == 0., fraction[..., net.element], 0.)
    return y[..., 3:end]+neutral, dust.GrainState(mass, count)


def _rhs(y, net, P, light, h0, span, solid, erosion):
    """In units of the total integration span, with energies divided by h0."""
    if erosion is None:
        x = y[3:]
    else:
        model, initial, _ = solid
        x, grains = _erode(jnp, net, model, initial, y)
        power = dust.opacities(model, grains).absorption*light*net.photon
        solid = model, grains, power
    h = h0*jnp.maximum(y[0], 1.e-12)
    T = h/_thermal(net, x)
    rho = CP*P/h
    ne = rho*(x @ net.electrons)
    number = rho*(x*net.weight)
    nH = number[0]+number[1]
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
        added, ir = dust.exchange(model, grains, power, light, ne, nH, T)
        absorbed += power.sum()
        escaped += ir
        heat += added
    dE = jnp.stack((heat, absorbed, escaped))/h0
    if erosion is not None:
        speed = dust.sputtering(model, nH, T)
        dx = jnp.concatenate((dx, speed*erosion))
    return span*jnp.concatenate((dE, dx))


_rates = jax.jit(_rhs)
_slopes = jax.jit(jax.jacfwd(_rhs))


def follow(net, pressure, sample, *, target, limit, flux=0., grains=None,
           sputter=False, tol=1.e-6):
    """Integrate a single pressure-confined parcel until target [K] or limit [s].

    The cold boundary is absorbing. The mixture is transparent and sees a
    constant scalar photon flux [cm⁻² s⁻¹ per group]. Pass (model,
    GrainState) per gram as grains for collisional cooling, IR and
    photoelectric heating. With sputter=True, each grain population
    erodes at its thermal rate, returning neutrals to the network.
    This diagnostic has no self-light or dynamical feedback.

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

    def mass(elements):
        # Legacy plasmas without atomic weights require reference abundances.
        return elements if net.atomic_weight is None else elements @ mass_fractions(net)

    if (np.any(mass(x @ net.members) > 1.+1.e-8) or _thermal(net, x) <= 0. or
            np.any(flux < 0.) or not np.isfinite(flux).all()):
        raise ValueError("Check the gas-phase abundances and radiation field")
    if not (0. < limit < np.inf and 0. < pressure < np.inf and 0. < tol < 1.):
        raise ValueError("Check the integration time, pressure and tolerance")
    lo, hi = 10.**net.logT[[0, -1]]
    if not lo*(1.-1.e-12) <= target < start < hi:
        raise ValueError("Temperatures must lie inside the rate table in cooling order")
    h0 = start*_thermal(net, x)
    solid = erosion = None
    initial = np.r_[1., 0., 0., x]
    if sputter and grains is None:
        raise ValueError("Sputtering requires grains")
    if grains is not None:
        model, population = jax.device_get(grains)
        if sputter and model.area_optics is not None:
            raise ValueError("Independent grain area is unsupported by parcel sputtering")
        if (not np.array_equal(model.photon, net.photon)
                or any(np.shape(a) != model.size.shape or not np.isfinite(a).all()
                       or np.min(a) < 0. for a in population)):
            raise ValueError("Use one grain distribution with matching photon bands")
        inventory = x @ net.members + np.asarray(dust.solid(model, net, population))
        if np.max(abs(mass(inventory)-1.)) > 1.e-8:
            raise ValueError("Gas and grains must partition the same gram of material")
        power = dust.opacities(model, population).absorption*flux*net.photon
        solid = model, population, power
        if sputter:
            if np.any((population.mass > 0.) != (population.number > 0.)):
                raise ValueError("Nonempty grain cohorts need both mass and number")
            r = np.asarray(dust.radius(model, population))
            erosion = np.divide(1., r, out=np.zeros_like(r), where=r > 0.)
            initial = np.r_[initial, np.zeros_like(r)]
    args = jax.device_put((net, pressure, flux, h0, limit, solid, erosion))

    def rhs(t, y):
        return np.asarray(_rates(y, *args))

    def jac(t, y):
        return np.asarray(_slopes(y, *args))

    def composition(y):
        return _erode(np, net, model, population, y)[0] if sputter else y[3:]

    def cold(t, y):
        return h0*y[0]-target*_thermal(net, composition(y))

    def top(t, y):
        return h0*y[0]-hi*_thermal(net, composition(y))

    cold.terminal = top.terminal = True
    result = solve_ivp(rhs, [0., 1.], initial, jac=jac, method="BDF",
                       rtol=tol, atol=tol*1.e-4, events=(cold, top))
    if not result.success or len(result.t_events[1]):
        raise ArithmeticError(result.message if not result.success else "Parcel too hot for rate table")
    conserved = x @ net.members
    x = result.y[3:].T
    extra = {}
    if sputter:
        x, remaining = _erode(np, net, model, population, result.y.T)
        liberated = (population.mass-remaining.mass) @ model.nuclei
        conserved = conserved + liberated/np.where(net.nuclei > 0., net.nuclei, 1.)
        extra = dict(dust_mass=remaining.mass, grain_count=remaining.number)
    if x.min() < -tol or np.max(abs(x @ net.members-conserved)) > tol:
        raise ArithmeticError("Charge populations left their physical range. Reduce tol")
    h, absorbed, emitted = h0*result.y[:3]
    return dict(time=limit*result.t, ions=x, temperature=h/_thermal(net, x),
                density=pressure*CP/h, enthalpy=h, binding=x @ net.binding,
                absorbed=absorbed, emitted=emitted, hit=bool(len(result.t_events[0])), **extra)
