"""Optically thin, isobaric cooling of mixed material before escape.

At fixed abundances and in the low-density limit, the elapsed time is
inversely proportional to pressure. Tabulate the thermodynamics in
collisional equilibrium, keeping elemental abundances as linear factors.
Optional fine-structure lines use the local density along the path.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import cloud_ratios, cooling_front, layer_depth
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import charge, composition, entropy_drive, line_cooling, matter
from .shear_drive import limit_circulation

CP = GAMMA/(GAMMA-1.)


def enabled(law):
    """Does the cloud law require a cooling trajectory?"""
    return getattr(law, "cooling_path", False) or getattr(law, "partial_cooling", False)


class Curve(NamedTuple):
    logT: jax.Array
    theta: jax.Array      # P/rho [erg/g] by temperature and element
    binding: jax.Array    # stored ionization energy [erg/g]
    electrons: jax.Array  # free electrons per gram
    power: jax.Array      # radiated erg cm³/g/s per electron
    neutral: jax.Array    # neutral excitation power divided by rho²
    lines: line_cooling.Lines | None = None
    bands: jax.Array | None = None  # photons cm³/g/s per electron [T, element, band]


@partial(jax.jit, static_argnames="spectrum")
def _curve(net, knots, spectrum=False):
    T = 10.**knots
    at = charge.interval(net.logT, T)
    zero = jnp.zeros((len(T), len(net.weight)))
    initial = zero+(net.electrons == 0.)
    x = charge.advance(net, initial, jnp.ones_like(T), at, (zero, zero), charge.STEADY)
    N = x*net.weight
    electrons = (x*net.electrons) @ net.members
    theta = K_B*T[:, None]*(N @ net.members + electrons)
    binding = (x*net.binding) @ net.members
    power = (N*charge.linear(net.power, at)) @ net.members
    neutral = jnp.zeros_like(power)
    if net.neutral_lines is not None:
        partner, target, table = net.neutral_lines
        pairs = N[:, partner]*N[:, target]
        neutral = (pairs*charge.linear(table, at)) @ net.members[target]
    bands = None
    if spectrum:
        def emission(row):
            i, w, n = row
            return (net.members.T*n) @ ((1.-w)*net.bands[i]+w*net.bands[i+1])
        bands = jax.lax.map(emission, (*at, N))
    return Curve(knots, theta, binding, electrons, power, neutral, bands=bands)


def table(net, curve=None, *, lines=False, spectrum=False):
    """Resolve recombination transitions between the supplied rate knots."""
    if lines and (net.fine_structure is None or curve is not None):
        raise ValueError("capture_lines requires a fine_structure table and per-ion cooling")
    if spectrum and curve is not None:
        raise ValueError("interface_light='path' requires per-ion cooling")
    knots = np.asarray(net.logT)
    if curve is not None:
        extra = np.asarray(curve[0])
        knots = np.union1d(knots, extra[(knots[0] < extra) & (extra < knots[-1])])
    count = np.maximum(1, np.ceil(100*np.diff(knots)).astype(int))
    index = np.r_[0, np.cumsum(count)]
    grid = np.interp(np.arange(index[-1]+1), index, knots)
    rates = _curve(net, grid, spectrum)
    if lines:
        rates, replacement = line_cooling.prepare(net, rates)
        rates = rates._replace(lines=replacement)
    return rates


def _elapsed(width, left, right):
    """Piecewise linear loss gives elapsed time = ΔE / logarithmic mean loss."""
    lo, hi = jnp.minimum(left, right), jnp.maximum(left, right)
    ratio = lo/jnp.where(hi > 0., hi, 1.)
    logratio = -jnp.log(jnp.maximum(ratio, 1.e-300))
    weight = jnp.where(ratio > 1.-1.e-6, 1.+.5*(1.-ratio),
                       logratio/jnp.maximum(1.-ratio, 1.e-6))
    dt = width*weight/jnp.where(hi > 0., hi, 1.)
    return jnp.where((width > 0.) & (lo <= 0.), jnp.inf, dt)


def _survival(width, left, right, dt, prior, hazard, deterministic):
    """Mean probability of remaining in the layer across one energy interval."""
    start = hazard*jnp.where(jnp.isfinite(prior), prior, 0.)
    if deterministic:
        # Linear loss in E is exponential loss in t. Integrate the
        # product of this exponential and the escape probability exactly.
        length = jnp.where(width > 0., width, 1.)
        time = jnp.where(jnp.isfinite(dt), dt, 0.)
        den = right-left + hazard*width
        delta = den*time/length
        num = right-left - left*jnp.expm1(-hazard*time)
        limit = right*time/length*(1.-delta/2.+delta**2/6.)
        regular = num/jnp.where(den != 0., den, 1.)
        near = jnp.isfinite(dt) & (abs(delta) < 1.e-4)
        mean = jnp.exp(-start)*jnp.where(near, limit, regular)
    else:
        # Integrate 1/(1+nu*t) in log(1+B*f), where f is fractional
        # energy released. This is exact at constant power even when
        # the escape time is much shorter than this interval.
        time = width/jnp.where(right > 0., right, 1.)
        # A rapidly increasing power can make the starting time scale
        # unrepresentative. Avoid undersampling the remainder of the path.
        B = hazard*jnp.minimum(time, 2.*dt)/(1.+start)
        stretch = jnp.log1p(B)
        safe = jnp.where(B > 0., B, 1.)
        norm = jnp.where(B > 0., stretch/safe, 1.)

        def sample(y):
            f = jnp.where(B > 0., jnp.expm1(y*stretch)/safe, y)
            t = _elapsed(f*width, right, (1.-f)*right+f*left)
            return norm*(1.+B*f)/(1.+start+hazard*jnp.where(jnp.isfinite(t), t, 0.))

        offset = .5/np.sqrt(3.)
        mean = .5*(sample(.5-offset)+sample(.5+offset))
        finite = jnp.where(jnp.isfinite(dt), dt, 0.)
        lower = jnp.where(jnp.isfinite(dt), 1./(1.+start+hazard*finite), 0.)
        mean = jnp.clip(mean, lower, 1./(1.+start))
    return jnp.where((right > 0.) & jnp.isfinite(prior), mean, 0.)


def _intervals(energy, rate, first, last):
    """Clip a cooling path to its endpoints in specific energy."""
    a, b = energy[..., :-1], energy[..., 1:]
    start = jnp.maximum(a, jnp.asarray(last)[..., None])
    stop = jnp.minimum(b, jnp.asarray(first)[..., None])
    width = jnp.maximum(0., stop-start)

    def sample(x):
        w = jnp.clip((x-a)/jnp.where(b > a, b-a, 1.), 0., 1.)
        return (1.-w)*rate[..., :-1]+w*rate[..., 1:]

    left, right = sample(start), sample(stop)
    dt = _elapsed(width, left, right)
    # NEI donors can contain less total energy than the CIE endpoint.
    # The table cannot describe a radiative descent to that endpoint.
    invalid = ((first <= last) | jnp.any(b < a, -1) | (first > energy[..., -1]) |
               (last < energy[..., 0]) | (last > energy[..., -1]))
    return width, left, right, dt, invalid


def _prior(dt):
    """Elapsed time at the high end of each energy interval."""
    prior = jnp.cumsum(dt[..., :0:-1], axis=-1)[..., ::-1]
    return jnp.concatenate((prior, jnp.zeros_like(dt[..., :1])), axis=-1)


def path(energy, rate, first, last, escape=None, deterministic=False):
    """Elapsed time and expected fraction of energy emitted before escape.

    Both tables run in increasing energy along their last axis. An
    intervening zero of the loss stalls cooling. The integral starts at
    the *high* energy end of each interval. No rates are extrapolated.
    """
    width, left, right, dt, invalid = _intervals(energy, rate, first, last)
    elapsed = jnp.where(invalid, jnp.inf, dt.sum(-1))
    if escape is None:
        return elapsed, None
    mean = _survival(width, left, right, dt, _prior(dt), escape[..., None], deterministic)
    lost = (width*mean).sum(-1)
    release = lost/jnp.where(first > last, first-last, 1.)
    return elapsed, jnp.where(invalid, 0., jnp.clip(release, 0., 1.))


def _centroid(dt, prior, hazard, deterministic):
    """Shift from the midpoint toward the hot end, exact for constant power."""
    z = hazard*jnp.where(jnp.isfinite(dt), dt, 0.)
    if not deterministic:
        start = hazard*jnp.where(jnp.isfinite(prior), prior, 0.)
        z = jnp.log1p(z/(1.+start))
    # For both survival laws z = log(S_hot/S_cold). The centroid
    # measured from the hot end is 1/z - 1/expm1(z).
    safe = jnp.maximum(z, 1.e-3)
    shift = -.5-1./safe-1./jnp.expm1(-safe)
    return jnp.where(z < 1.e-3, z*(1./12.-z*z/720.), shift)


def spectral_weights(energy, rate, first, last, escape=None, deterministic=False, *, returns=True):
    """Energy fractions at each knot for captured and escaping material.

    Interpolate photons per erg linearly in energy. Captures cool all
    the way, even if only part of the descent sets the growth time.
    Leave any energy below a stall unassigned. Escapers weight each
    interval by its mean survival minus the final return probability.
    """
    width, left, right, dt, invalid = _intervals(energy, rate, first, last)
    prior = _prior(dt)
    active = ~invalid[..., None] & jnp.isfinite(prior) & (right > 0.)
    a, b = energy[..., :-1], energy[..., 1:]
    offset = jnp.maximum(0., jnp.asarray(last)[..., None]-a)

    def assign(amount, norm, shift=0.):
        w = (offset+(.5+shift)*width)/jnp.where(b > a, b-a, 1.)
        # At a zero of the power use the yield on the emitting side.
        w = jnp.where(rate[..., :-1] == 0., 1., jnp.where(rate[..., 1:] == 0., 0., w))
        w = jnp.clip(w, 0., 1.)
        q = jnp.where(active, amount, 0.)/jnp.where(norm > 0., norm, 1.)[..., None]
        zero = jnp.zeros_like(q[..., :1])
        return jnp.concatenate((q*(1.-w), zero), -1)+jnp.concatenate((zero, q*w), -1)

    full = assign(width, first-last)
    if escape is None:
        return full, None
    elapsed = dt.sum(-1)
    depth = escape*jnp.where(jnp.isfinite(elapsed), elapsed, 0.)
    p = jnp.exp(-depth) if deterministic else 1./(1.+depth)
    p = jnp.where(returns & jnp.isfinite(elapsed), p, 0.)
    hazard = jnp.asarray(escape)[..., None]
    mean = _survival(width, left, right, dt, prior, hazard, deterministic)
    excess = jnp.maximum(mean-p[..., None], 0.)
    shift = _centroid(dt, prior, hazard, deterministic)*mean/jnp.where(excess > 0., excess, 1.)
    lost = width*excess
    return full, assign(lost, lost.sum(-1), jnp.clip(shift, 0., .5))


def eddy_heat(model, s):
    """Early dissipation per captured gram [erg/g] including pressure work."""
    if not model.capture_eddy_heat:
        return 0.
    # Local sigma includes all three components.
    work = GAMMA if model.displacement else 1.
    return .5*model.capture_eddy_heat*work*s.sigma**2


def background(model, s, blend):
    """Common velocity variance and total to thermal pressure ratio.

    Try a common 1D velocity variance u² at both edges, such that
    P_c + rho_c u² = P_h + rho_h u². Limit it to the motions present
    in both donors. The same specific turbulent enthalpy is then
    present on both sides and cancels in the heat flux.
    """
    pressure = blend.pressure
    hot = s.pressure/s.rho + .5*(1.-blend.speed_ratio**2)*s.slip**2/CP
    contrast = s.cold_pressure/s.temperature - pressure/hot
    match = (pressure-s.cold_pressure)/jnp.where(contrast > 0., contrast, 1.)
    face = s.cold_sigma**2 if model.shear_drive is None else s.face_variance
    available = jnp.minimum(face, (s.confining-s.pressure)/s.rho)
    u2 = jnp.where(contrast > 0., jnp.maximum(0., jnp.minimum(match, available)), 0.)
    u2 *= model.layer_support
    return u2, 1.+u2/hot


def front_theta(model, s, blend, theta):
    """Patch thermal pressure divided by density at the common variance."""
    if not model.layer_support:
        return theta
    u2, ratio = background(model, s, blend)
    return (theta+u2[..., None])/ratio[..., None]


def _driven(p, opt, s, blend, cold, h):
    """In the radiating zone Y is small and total enthalpy rises by dh/(1-g)."""
    variance, ratio = background(opt.medium, s, blend)
    hot, slip = incident(p, opt, s, blend)
    g = opt.medium.shear_drive.fraction(cold, hot, slip, variance)
    excess = jnp.maximum(0., h-cold[..., None])
    return g, (g/((1.-g)*CP*ratio))[..., None]*excess


def _mixture(p, opt, s, blend=None, *, sputtering=False, hot_fraction=None, ceiling=False,
             with_front=False):
    """Energy, cooling power and abundances along the mixed donor's path.

    For sputtering, replace the final atomic abundances with nH/P,
    including paired nuclei and their contribution to the pressure.
    """
    net, model, grid = p.plasma, opt.medium, p.medium.capture
    ni = len(net.weight)
    hot = matter.layers(s.passive_hot, model.layers)[..., :ni].sum(-2)
    cold = matter.feed(s.passive_cold, model.layers, model.exchange_depth, ni)
    cold = jnp.where(s.present[..., None], cold, hot)
    T = s.temperature/(K_B*(cold @ (net.weight+net.electrons)))
    if blend is None:
        blend = cloud_ratios.blends(s, model.clouds)
    f = blend.hot if hot_fraction is None else jnp.broadcast_to(hot_fraction, s.M.shape)
    mixed = f[..., None]*hot + (1.-f[..., None])*cold
    abundance = mixed @ net.members if composition.variable(p) else None
    if model.molecular is not None:
        # Freeze molecules on this unresolved path. Their binding cancels
        # between its endpoints. Only the remaining atomic gas assumes CIE.
        paired = mixed[..., -1:]
        mixed = mixed.at[..., -1].set(0.)
        abundance = mixed @ net.members
    first = CP*(f*(s.pressure/s.rho)+(1.-f)*s.temperature)
    b = blend.speed_ratio
    first += .5*model.slip_heat*f*(1.-b*b*f)*s.slip**2
    if model.capture_eddy_heat:
        first += f*eddy_heat(model, s)
    if opt.mode == "nei":
        first += mixed @ net.binding

    def sum_elements(values):
        if abundance is None:
            return jnp.sum(values, -1)
        return abundance @ values.T

    theta = sum_elements(grid.theta)
    if model.molecular is not None:
        theta += paired*net.weight[-1]*K_B*10.**grid.logT
    energy = CP*theta
    if opt.mode == "nei":
        energy += sum_elements(grid.binding)
    i, w = charge.interval(grid.logT, T)
    if abundance is None:
        last = (1.-w)*energy[i]+w*energy[i+1]
    else:
        e = jnp.take_along_axis(energy, jnp.stack((i, i+1), -1), axis=-1)
        last = (1.-w)*e[..., 0]+w*e[..., 1]
    front = None
    if isinstance(model.shear_drive, entropy_drive.EntropyDrive):
        incoming, _ = incident(p, opt, s, blend)
        edge, allowed = entropy_drive.edges(model, s, blend, with_check=True)
        front = entropy_drive.table(energy, theta, last, incoming, *edge,
                                    iterations=model.shear_drive.iterations,
                                    binding=opt.mode == "nei")
        front = front._replace(ok=front.ok & allowed)
        theta = blend.pressure[..., None]/front.density
    else:
        theta = front_theta(model, s, blend, theta)
        if model.shear_drive is not None:
            theta += _driven(p, opt, s, blend, last, energy)[1]
    electrons = sum_elements(grid.electrons)
    # H and He share one multiplier per gram. Neutral excitation counts
    # both the target atom and its H or He collision partner.
    H = 1. if abundance is None else abundance[..., :1]
    colliders = abundance
    if model.molecular is not None:
        # These pretabulated neutral rates combine H and He. Use total H
        # nuclei as their common proxy on the capture path only.
        H = H+paired
        colliders = abundance.at[..., :1].set(H)
    loss = sum_elements(grid.power)*electrons + H*sum_elements(grid.neutral)
    if grid.lines is not None:
        loss += line_cooling.emission(grid.lines, blend.pressure, theta, electrons, colliders,
                                      ceiling=ceiling)
    if p.curve is not None:
        loss = net.nuclei[0]**2*jnp.interp(grid.logT, *p.curve, left=0.)
    # Specific radiated power is rho * loss = P * loss / theta.
    supported = s.active & (T >= 10.**grid.logT[0]*(1.-1.e-12))
    supported &= T <= 10.**grid.logT[-1]*(1.+1.e-12)
    supply = net.nuclei[0]*H/theta if sputtering else abundance
    data = T, supported, first, last, energy, loss/theta, electrons, loss, supply
    return (data, front) if with_front else data


def goal(law, first, last):
    """Energy reached when the mixed gas meets the law's cooling criterion."""
    fraction = getattr(law, "cooling_fraction", 1.)
    return last if fraction == 1. else last+(1.-fraction)*(first-last)


def thermal(grid, mode, energy, abundance):
    """P/rho along an equilibrium capture path."""
    binding = 0.
    if mode == "nei":
        binding = grid.binding.sum(-1) if abundance is None else abundance @ grid.binding.T
    return (energy-binding)/CP


def incident(p, opt, s, blend):
    """Wind enthalpy and tangential slip after any shock on this path."""
    hot = CP*s.pressure/s.rho
    if opt.mode == "nei":
        ions = matter.layers(s.passive_hot, opt.medium.layers)[..., :len(p.plasma.weight)]
        hot += ions.sum(-2) @ p.plasma.binding
    slip = blend.speed_ratio*s.slip
    return hot+.5*(s.slip**2-slip**2), slip


def _front(p, opt, s, blend, path_data, front):
    T, active, _, cold, h, _, _, loss, z = path_data
    if blend is None:
        blend = cloud_ratios.blends(s, opt.medium.clouds)
    hot, slip = incident(p, opt, s, blend)
    hot += eddy_heat(opt.medium, s)
    if p.curve is not None:
        active &= jnp.log10(T) >= p.curve[0][0]-1.e-12
    if front is not None:
        top = jnp.where(active & front.ok, front.hot, cold)
        return cooling_front.tabulated(front.energy, front.density, loss*front.density**2,
                                       cold, top, slip, to_cloud=opt.medium.skin_heat, drive=0.)
    theta = thermal(p.medium.capture, opt.mode, h, z)
    theta = front_theta(opt.medium, s, blend, theta)
    rho = blend.pressure[..., None]/theta
    g = None
    if opt.medium.shear_drive is not None:
        g, extra = _driven(p, opt, s, blend, cold, h)
        # Keep the wind density unchanged. Inside the bright layer,
        # correct the volume emissivity and the enthalpy interval.
        loss = loss*(theta/(theta+extra))**2/(1.-g[..., None])
    return cooling_front.tabulated(h, rho, loss*rho**2, cold, jnp.where(active, hot, cold),
                                   slip, opt.medium.clouds.law.thin_front, opt.medium.skin_heat,
                                   drive=g)


def fields(p, opt, s, *, hot_fraction=None):
    """Time to reach the cloud kinetic temperature and optional escaped heat."""
    clouds = opt.medium.clouds
    supported_shock = isinstance(opt.medium.shear_drive, entropy_drive.EntropyDrive) and clouds.law.postshock
    if supported_shock:
        s = s._replace(shock_variance=entropy_drive.wind_variance(opt.medium, s))
    blend = cloud_ratios.blends(s, clouds)
    if hot_fraction is None and getattr(clouds.law, "n_paths", 1) > 1:
        fields = jax.lax.map(lambda item: _fields(p, opt, s, item), blend)
        if supported_shock:
            # The head intercepts a finite flow through its projected
            # disk. Path 0 draws from the side and the wake.
            mu, _ = cloud_ratios.windward(s, clouds.law)
            limit = jnp.minimum(fields["capture_limit"][1:], mu[1:]*jnp.abs(s.slip))
            fields["capture_limit"] = fields["capture_limit"].at[1:].set(limit)
    else:
        fields = _fields(p, opt, s, blend, hot_fraction)
    if supported_shock:
        fields["shock_variance"] = s.shock_variance
    return fields


def _demand(s, depth, budget):
    """Fraction of the surface mass, wind mass and open volume per g/s."""
    if s.hot_mass is None:
        raise ValueError("Supply the diffuse mass to budget radiating layers")
    cold = jnp.where(s.M > 0., depth*s.M, 1.)
    hot = jnp.where(s.hot_mass > 0., s.hot_mass, 1.)
    # rho is intrinsic. hot/rho is the volume open to the wind.
    c = budget.capacity
    volume = jnp.where(c > 0., s.rho/(hot*jnp.where(c > 0., c, 1.)), 0.)
    return jnp.stack((budget.cloud_time/cold, budget.wind_time/hot, volume), axis=-1)


def _fields(p, opt, s, blend, hot_fraction=None):
    clouds, grid = opt.medium.clouds, p.medium.capture
    law = clouds.law
    path_data, front = _mixture(p, opt, s, blend, hot_fraction=hot_fraction, with_front=True)
    if getattr(law, "thin_front", None) is not None:
        inverse, _ = _front(p, opt, s, blend, path_data, front)
        drive = opt.medium.shear_drive
        if drive is None:
            return dict(inv_capture=inverse)
        radius = s.radius*jnp.cbrt(s.retained)
        cold = path_data[3]
        fields = dict(inv_capture=inverse)
        if front is not None:
            slip = blend.speed_ratio*s.slip
            flux = entropy_drive.flux(drive, front, cold, slip, blend.hot, radius, inverse)
            loss = path_data[7]*front.density**2
            if drive.inventory:
                budget = layer_depth.inventory(front.energy, front.density, loss, cold, front.hot,
                                               slip, blend.hot, opt.medium.skin_heat, xp=jnp)
                capacity = budget.capacity
                fields["layer_demand"] = _demand(s, opt.medium.exchange_depth, budget)
            else:
                capacity = layer_depth.capacity(front.energy, loss, cold, front.hot, slip,
                                                opt.medium.skin_heat, xp=jnp)
            flux = jnp.minimum(flux, drive.width*radius*capacity)
            strength = jnp.where(front.ok, front.share, 0.)
        else:
            hot, slip = incident(p, opt, s, blend)
            variance, ratio = background(opt.medium, s, blend)
            flux = drive.flux(blend.pressure*ratio, variance, cold, hot, slip,
                              blend.hot, radius, inverse)
            strength = drive.fraction(cold, hot, slip, variance)
        # Gas must circulate through the real cloud even if the isobar
        # compresses the edge of the layer to a much higher density.
        flux = limit_circulation(flux, s.cold_pressure/s.temperature, s.face_variance, blend.hot)
        return dict(fields, capture_limit=flux/s.rho, layer_drive=strength)
    T, supported, first, last, energy, rate = path_data[:6]
    escape = None
    if hot_fraction is None and getattr(law, "partial_cooling", False):
        escape = law.escape_rate(s, clouds)/s.pressure
    # A rate that vanishes at thermal equilibrium can give infinite
    # time to remove the last infinitesimal excess. A cloud law may
    # specify how much of that excess sets its entrainment timescale.
    fraction = getattr(law, "cooling_fraction", 1.)
    target = goal(law, first, last)
    endpoint = target
    if p.curve is not None:
        # The cutoff is a knot. Its nonzero rate must not be interpolated
        # backward into the interval where the supplied loss vanishes.
        cutoff = p.curve[0][0]
        knot = jnp.minimum(jnp.searchsorted(grid.logT, cutoff), len(grid.logT)-1)
        endpoint = jnp.maximum(target, energy[..., knot])
    elapsed, release = path(energy, rate, first, endpoint, escape,
                            getattr(law, "deterministic", False))
    if p.curve is not None:
        stalled = jnp.log10(T) < cutoff-1.e-12
        if fraction < 1.:
            stalled = target < energy[..., knot]
        elapsed = jnp.where(stalled, jnp.inf, elapsed)
        if release is not None:
            available = jnp.maximum(first-endpoint, 0.)
            release *= available/jnp.where(first > last, first-last, 1.)
    rates = dict(inv_capture=jnp.where(supported, blend.pressure/jnp.maximum(elapsed, 1.e-30), 0.))
    if release is not None:
        rates["release"] = jnp.where(supported, release, 0.)
    return rates


def _moments(rule, depth):
    """Survival-weighted mean and mean square of the incident hot fraction."""
    # A uniform prior per gram of new gas in X. Integrate in sqrt(X)
    # to resolve a narrow return window near the cold endpoint.
    z, w = np.polynomial.legendre.leggauss(rule.nodes)
    u = .5*(z+1.)
    x, dx = rule.max_fraction*u**2, w*u
    tau = jax.lax.map(depth, jnp.asarray(x))
    # Only relative probabilities enter. Stalled paths have infinite depth.
    first = tau.min(0)
    survival = jnp.exp(jnp.where(jnp.isfinite(first), first, 0.)-tau)
    norm, a, b = jnp.tensordot(np.stack((dx, dx*x, dx*x*x)), survival, axes=1)
    mass = jnp.where(norm>0., norm, 1.)
    return a/mass, b/mass


def window(p, opt, s, live):
    """Event moments conditional on cooling before eddy escape in each bin."""
    def evaluate():
        head = s.radius if s.retained is None else s.radius*jnp.cbrt(s.retained)
        scale = head*(1.+jnp.sqrt(s.chi))
        escape = jnp.abs(s.slip)/jnp.where(scale>0., scale, 1.)

        def depth(x):
            rate = fields(p, opt, s, hot_fraction=x)["inv_capture"]
            valid = (rate>0.) & (scale>0.) & (live>0.)
            return jnp.where(valid, escape/jnp.where(valid, rate, 1.), jnp.inf)

        return _moments(opt.medium.selective_capture, depth)

    zero = jnp.zeros_like(live)
    return jax.lax.cond(jnp.any(live>0.), evaluate, lambda: (zero, zero))


def _spectrum(p, opt, s, full, partial, blend=None):
    bands = p.medium.capture.bands
    if bands is None:
        raise ValueError("Build the cooling table with spectrum=True")
    data, front = _mixture(p, opt, s, blend, with_front=True)
    _, supported, first, last, E, rate, electrons, loss, abundance = data
    clouds = opt.medium.clouds
    law = clouds.law
    escape = law.escape_rate(s, clouds)/s.pressure if getattr(law, "partial_cooling", False) else None
    if getattr(law, "thin_front", None) is not None:
        _, captured = _front(p, opt, s, blend, data, front)
        escaped = None
    else:
        captured, escaped = spectral_weights(E, rate, first, last, escape,
                                             getattr(law, "deterministic", False), returns=s.inv_cool > 0.)
    full, partial = jnp.asarray(full), jnp.asarray(partial)
    heat = full[..., None]*captured
    if escaped is not None:
        heat += partial[..., None]*escaped
    heat = jnp.where(supported[..., None], heat, 0.)
    # Combine intervals before multiplying by the band table. No array
    # carries a cell, temperature and frequency axis simultaneously.
    coeff = heat*(electrons/jnp.where(loss > 0., loss, 1.))
    if abundance is None:
        photons = coeff @ bands.sum(1)
    else:
        by_element = coeff @ bands.reshape((len(bands), -1))
        by_element = by_element.reshape((*coeff.shape[:-1], *bands.shape[1:]))
        photons = (by_element*abundance[..., None]).sum(-2)
    return photons, jnp.maximum(full+partial-heat.sum(-1), 0.)


def combine(p, opt, s, budgets):
    """Photons and assigned heat for a separate budget per cooling path.

    The leading axis is the mixture. There can be separate prompt and
    reserved budgets for each mixture. Evaluate one spectrum at a time.
    """
    blends = cloud_ratios.blends(s, opt.medium.clouds)

    def emit(i, total):
        blend = jax.tree.map(lambda x: x[i], blends)
        photons, missing = _spectrum(p, opt, s, 1., 0., blend)
        return (total[0]+budgets[i][..., None]*photons,
                total[1]+budgets[i]*(1.-missing))

    empty = jnp.zeros((*budgets.shape[1:], len(p.plasma.photon))), jnp.zeros_like(budgets[0])
    return jax.lax.fori_loop(0, len(blends.hot), emit, empty)


def spectrum(p, opt, s, full=1., partial=0.):
    """Band photons and unassigned energy for two prompt heat budgets [erg].

    Supply full cooling of condensed gas and partial cooling of escapers
    separately. Unassigned energy has no accessible trajectory. Radiation
    outside the transported bands also contributes to the bolometric loss.
    """
    clouds = opt.medium.clouds
    if getattr(clouds.law, "n_paths", 1) == 1:
        return _spectrum(p, opt, s, full, partial)
    if s.inv_capture is None:
        s = s._replace(**fields(p, opt, s))
    # Each captured gram pays the same mechanical cost. Apportion the
    # photons by captured mass.
    photons, assigned = combine(p, opt, s, clouds.law.shares(s))
    return jnp.asarray(full)[..., None]*photons, full*jnp.maximum(1.-assigned, 0.)+partial
