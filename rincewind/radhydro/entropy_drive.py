"""Carry the energy of wind eddies through a radiating cloud surface."""

from dataclasses import dataclass, field
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..physics import GAMMA
from .shear_drive import limit_circulation

CP = GAMMA/(GAMMA-1.)


@dataclass(frozen=True)
class EntropyDrive:
    """Assume a constant turbulent share of isobaric heat exchange.

    reversible_compression allows adiabatic amplification of the cold
    edge dispersion. Check the work on resident gas with compression_work.
    Match both edge dispersions. Limit the shear correlation, estimated
    depth in head radii and normal ram pressure change relative to pressure.
    iterations controls the approximation to the supported isobar.
    inventory also limits how much resident and wind material and open
    volume the steady layers can use together. See docs/layer-budget.md.
    """

    reversible_compression: bool = field(default=False, kw_only=True)
    correlation: float = .15
    width: float = .5
    ram: float = .03
    iterations: int = 3
    inventory: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.reversible_compression, bool):
            raise ValueError("reversible_compression must be a bool")
        if not 0. < self.correlation <= 1. or not 0. < self.ram <= 1.:
            raise ValueError("Choose correlation and ram in (0, 1]")
        if not isfinite(self.width) or self.width <= 0.:
            raise ValueError("The maximum layer width must be positive")
        if not isinstance(self.iterations, int) or self.iterations < 1:
            raise ValueError("Use at least one iteration for the pressure curve")
        if not isinstance(self.inventory, bool):
            raise ValueError("inventory must be True or False")


class Path(NamedTuple):
    """Supported equilibrium curve and properties of the two donors."""

    energy: jax.Array
    density: jax.Array
    share: jax.Array
    support: jax.Array       # lower bound on turbulent fraction of pressure
    start: jax.Array         # total pressure per unit density at the cold edge
    end: jax.Array
    pressure: jax.Array
    variance: jax.Array      # one-dimensional cold edge velocity variance
    hot: jax.Array           # gas enthalpy plus net random enthalpy of wind
    ok: jax.Array


def wind_variance(model, s):
    """Limit random enthalpy by the kinetic energy and work charged to the wind."""
    normal = jnp.maximum(0., (s.confining-s.pressure)/s.rho)
    work = GAMMA if model.displacement else 1.
    available = (.5*work/CP)*s.sigma**2
    return model.layer_support*jnp.minimum(normal, available)


def _compressed(p, theta, variance, wind):
    """Solve p = theta*y + variance*y^(5/3) for density ratio y >= 1."""
    raised = p > (1.+1.e-12)*(theta+variance)
    p = jnp.maximum(p, theta+variance)
    # For a final random pressure fraction t, a*y=1-t and b*y=t^(3/5).
    # Interpolate (a+b)*y in f, matching both values and slopes at
    # f=0 and f=1. Apply Newton's method to the cube root of y.
    a = theta/p
    b = (variance/p)**.6
    f = a/(a+b)
    y = (1.+f*(1.-f)*(.4+.6*f))/(a+b)
    S = variance*y**(2./3.)
    for _ in range(3):
        z = 1.+(p/y-theta-S)/(3.*theta+5.*S)
        y, S = y*z**3, S*z**2
    S = jnp.where(raised, S, variance)
    allowed = ~raised | (S <= (1.+1.e-12)*wind)
    return S, allowed, jnp.where(raised, p/(theta+S), 1.)


def compression_work(p, theta, variance, wind):
    """Test reversible compression of a resident cloud face.

    p is total layer pressure divided by the original face density.
    theta is face gas pressure per mass. variance and wind are the
    one-dimensional face variance and its wind ceiling, all in erg/g.
    Return the hypothetical compressed state even if allowed is false.
    Work and energy are per compressed gram. The live wind does not pay
    these formation costs. See docs/eddy-compression.md.
    """
    p, theta, variance, wind = map(jnp.asarray, (p, theta, variance, wind))
    S, allowed, y = _compressed(p, theta, variance, wind)
    logy = jnp.log(y)
    stored = 1.5*variance*jnp.expm1((2./3.)*logy)
    slow = theta*logy+stored
    sweep = (y-1.)/y
    piston = p*sweep
    directed = .5*(p-theta-variance)*sweep
    # Convexity in specific volume bounds the loss from below. Use
    # this bound when the difference is small compared to its terms.
    loss = jnp.maximum(theta*logy, piston-directed-stored)
    return dict(ratio=y, variance=S, allowed=allowed, stored=stored, slow=slow,
                piston=piston, directed=directed, loss=loss)


def edges(model, s, blend, *, with_check=False):
    """Total pressure and assigned edge variances, optionally with admissibility."""
    wind = wind_variance(model, s)
    shocked = s.pressure/s.rho + .5*(1.-blend.speed_ratio**2)*s.slip**2/CP
    pressure = blend.pressure*(1.+wind/shocked)
    ratio = pressure/s.cold_pressure
    room = s.temperature*jnp.maximum(0., ratio-1.)
    donor, allowed = s.face_variance, True
    if model.shear_drive.reversible_compression:
        donor, allowed, _ = _compressed(ratio*s.temperature, s.temperature, donor, wind)
    cloud = jnp.minimum(room, jnp.minimum(donor, wind))
    edge = pressure, cloud, wind
    return (edge, allowed) if with_check else edge


def table(h, theta, cold, hot, pressure, cloud, wind, *, iterations=3, binding=True):
    """Integrate the entropy relation on all surfaces at once.

    h is gas enthalpy including any chemical energy I, theta is
    thermal pressure / density. Use a cumulative integral in I and
    algebraic Newton steps. See layer_entropy.table for an independent
    bin-by-bin solution including the region beyond the hot edge.
    """
    cold, hot, pressure, cloud, wind = map(jnp.asarray, (cold, hot, pressure, cloud, wind))

    def value(x):
        w = jnp.clip((x[..., None]-h[..., :-1])/jnp.diff(h), 0., 1.)
        return theta[..., 0]+jnp.sum(w*jnp.diff(theta), axis=-1)

    hot = jnp.maximum(hot, cold)
    lo, hi = value(cold), value(hot)
    start, end = lo+cloud, hi+wind
    # Work only between the two donor temperatures. The first and
    # last clipped knots now sit exactly on the two edges.
    gas = jnp.clip(theta, lo[..., None], hi[..., None])
    d = (start/end)**(2./3.)
    top = wind-d*cloud
    base = jnp.where(end > start, end-d*start, 1.)
    pc = cloud/start
    ok = (hi > lo) & (hot <= h[..., -1]) & (cold >= h[..., 0])
    correction = 0.
    if binding:
        I = jnp.clip(h, cold[..., None], hot[..., None])-CP*gas
        increment = jnp.diff(I)
        ok &= jnp.all(increment >= -1.e-10*gas[..., 1:], axis=-1)
        correction = (2./3.)*jnp.maximum(0., I[..., -1]-I[..., 0])
    # The rising isobar has d <= Z <= 1. Bracket the share before
    # solving. Use its upper bound for regularity and lower for flux.
    lower = top/(base+correction)
    ok &= top < (base+d*correction)*(.6+.4*pc)

    # With Q = theta + S and Z = (Q / Q_hot)^(2/3),
    # d[(S - share Q) Z] = (2/3) share Z dI.
    # Freeze the integral during each correction. Use the exact
    # boundary conditions to determine the heat fraction.
    def update(_, data):
        S, share = data
        Q = gas+S
        Z = (Q/end[..., None])**(2./3.)
        integral = 0.
        if binding:
            parts = (Z[..., :-1]+Z[..., 1:])*jnp.maximum(0., increment)/3.
            zero = jnp.zeros_like(parts[..., :1])
            integral = jnp.concatenate((zero, jnp.cumsum(parts, axis=-1)), axis=-1)
            share = top/(base+integral[..., -1])
        a = share[..., None]
        edge = ((cloud-share*start)*d)[..., None]
        target = (edge+a*integral)/Z
        error = S-a*Q-target
        slope = 1.-a+(2./3.)*(S/Q-a)
        S = S-error/jnp.maximum(slope, 1.e-12)
        S = jnp.clip(S, 0., end[..., None]-gas)
        S = jnp.where(gas <= lo[..., None], cloud[..., None], S)
        S = jnp.where(gas >= hi[..., None], wind[..., None], S)
        return S, share

    # At uniform turbulent pressure fraction the seed is linear in
    # thermal pressure per mass plus two thirds of the binding change.
    x = gas-lo[..., None]
    if binding:
        x += (2./3.)*(I-I[..., :1])
    fraction = x/jnp.where(x[..., -1:] > 0., x[..., -1:], 1.)
    S = cloud[..., None]+(wind-cloud)[..., None]*fraction
    S, share = jax.lax.fori_loop(0, iterations, update, (S, top/base))
    energy = h+CP*(S-cloud[..., None])
    density = pressure[..., None]/(theta+S)
    return Path(energy, density, share, jnp.minimum(pc, lower), start, end,
                pressure, cloud, hot+CP*(wind-cloud), ok)


def flux(model, path, cold, slip, marker, radius, inverse):
    """Maximum supported wind uptake per area [g/cm²/s]."""
    p = path
    excess = jnp.maximum(0., p.hot-cold)+.5*slip**2
    xmax = excess/CP
    # Bound covariances of velocity and the wind fraction. Requiring
    # D/sigma <= width introduces the maximum of Y(1-Y)^4.
    recycled = (1.-marker)/jnp.where(marker > 0., marker, 1.)
    demand = jnp.maximum(xmax, p.start*recycled)
    demand = jnp.maximum(demand, 4.*(p.start+(256./3125.)*xmax))
    limit = jnp.sqrt(p.support/demand)
    shear = model.correlation*p.support/jnp.where(slip != 0., jnp.abs(slip), 1.)
    limit = jnp.where(slip != 0., jnp.minimum(limit, shear), limit)
    # Cloud material passes in both directions. Count both crossings.
    limit = limit_circulation(limit, 1./p.start, p.variance, marker)
    # Isobaric error due to the neglected normal acceleration.
    k = .5*slip**2/jnp.where(excess > 0., excess, 1.)
    above = jnp.maximum(2.*k-1., 0.)**2/jnp.where(k > 0., 4.*k, 1.)
    change = xmax*jnp.maximum(1.-k, above)
    limit = jnp.minimum(limit, jnp.sqrt(model.ram/jnp.where(change > 0., change, 1.)))
    width = 2.*model.width*radius*inverse/p.end
    result = p.pressure*jnp.minimum(limit, width)
    return jnp.where(p.ok & (marker > 0.), result, 0.)


def _partition(model, s, book, released):
    """Total release, energy reaching the surface and incoming eddies by path."""
    from ..cloud_ratios import blends

    law = model.clouds.law
    weight = law.shares(s) if law.n_paths > 1 else 1.
    blend = blends(s, model.clouds)
    _, cloud, wind = edges(model, s, blend)
    imported = jnp.minimum(CP*wind*book.grow, book.eddy_loss)
    carried = jnp.minimum(CP*cloud*book.grow, imported)
    donor = jnp.maximum(released-book.eddy_loss, 0.)
    net = imported-carried
    through = model.skin_heat*(donor+net)
    return weight*released, weight*through, weight*carried


def retain(model, s, book):
    """Budget stirring, heat and the random enthalpy arriving with captured gas."""
    _, through, carried = _partition(model, s, book, book.radiation-book.partial)
    # Compression by cooling gas can supply random motions even at
    # negligible shear. Split only the energy the wind actually released.
    power = jnp.clip(s.layer_drive, 0., 1.)*through
    if model.clouds.law.n_paths > 1:
        power, through, carried = power.sum(0), through.sum(0), carried.sum(0)
    return power, through-power, carried[..., None]*jnp.asarray(model.layers)


def light(model, s, book):
    """Prompt and reserved heat on each patch after remnant loss."""
    kept = book.carried.sum(-1)
    released = book.radiation+kept-book.partial
    full, reserve, eddies = _partition(model, s, book, released)
    incoming = eddies.sum(0)
    fraction = kept/jnp.where(incoming > 0., incoming, 1.)
    prompt = jnp.maximum(full-reserve-fraction*eddies, 0.)
    return jnp.stack((prompt, reserve), axis=1)
