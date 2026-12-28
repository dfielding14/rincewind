"""Isotropic turbulent energy and outer scale in a gamma = 5/3 gas.

Each row of U contains mass, momentum, total energy and wind mass.
Each row of KL contains turbulent energy K and its first length moment
K L. With separate_wakes the stellar pair is followed by the wake pair.
U[:, 2] includes all eddy energy. Use consistent units, e.g. g, cm and s.
"""

from dataclasses import dataclass
from math import isfinite

import jax
import jax.numpy as jnp

from . import bands, bounded
from .turbulence import eligible


@dataclass(frozen=True)
class Cascade:
    """Direct stellar power fraction, driving length and closure coefficients."""

    fraction: float = 0.
    length: float = 0.
    decay: float = 1.25
    growth: float = 0.
    mixing: float = 0.
    separate_wakes: bool = False
    flux_memory: bool = False
    ejecta_drag: float = 0.

    @property
    def width(self):
        """Number of inventory columns for the chosen eddy populations."""
        return 4 if self.separate_wakes else 2

    @property
    def flux_width(self):
        """Signed heat, total K and population length fluxes for finite-speed mixing."""
        return 2+self.width//2 if self.flux_memory else 0

    def __post_init__(self):
        if self.separate_wakes not in (False, True):
            raise ValueError("Use separate_wakes=True or False")
        if self.flux_memory not in (False, True) or (self.flux_memory and not self.mixing):
            raise ValueError("Use flux_memory=True only with positive radial mixing")
        if not all(isfinite(x) and x >= 0. for x in vars(self).values()):
            raise ValueError("Use finite, nonnegative cascade parameters")
        if self.fraction >= 1. or (self.fraction > 0. and self.length == 0.):
            raise ValueError("Require fraction < 1 and a positive driving length for stellar stirring")
        if self.ejecta_drag > 1.:
            raise ValueError("Choose ejecta_drag in [0, 1]")


def inject(energy, length, *, separate=False):
    """Allocate an existing energy input to eddies. Leave separate wakes quiet."""
    pair = jnp.stack((energy, energy*length), axis=-1)
    if separate:
        return jnp.concatenate((pair, jnp.zeros_like(pair)), axis=-1)
    return pair


def total(KL):
    """Total energy and first moment of eddy size in each cell."""
    return KL if KL.shape[-1] == 2 else KL[..., :2]+KL[..., 2:]


def energy(KL):
    """Extensive turbulent energy K, including both populations if present."""
    return total(KL)[..., 0]


def mix_ejecta(model, KL, old_mass, new_mass, supplied):
    """Thermalize eddy motion as the wind picks up fresh stellar ejecta.

    Apply between the two half deposits of stellar power. With full drag
    and no advection the remaining fraction is old_mass / new_mass.
    """
    q = model.ejecta_drag*supplied
    lost = jnp.minimum(2.*q/(old_mass+new_mass+q), 1.)
    return KL*(1.-lost[:, None]), lost*energy(KL)


def fields(mass, KL):
    """Specific turbulent energy [erg/g] and energy-weighted outer scale [cm]."""
    K, moment = total(KL).T
    return K/mass, moment/jnp.where(K > 0., K, 1.)


def cloud_length(KL, radius):
    """Length reproducing the sum of stellar and wake variances at this radius."""
    K, mean = fields(1., KL)
    if KL.shape[-1] == 2:
        return mean
    a, la = fields(1., KL[:, :2])
    b, lb = fields(1., KL[:, 2:])
    # u(R)^2 = 2 R^(2/3) sum_j k_j / max(R,L_j)^(2/3).
    def weight(K, L):
        return K/jnp.cbrt(jnp.where(K > 0., jnp.maximum(radius, L), 1.))**2
    w = weight(a, la)+weight(b, lb)
    length = (K/jnp.where(w > 0., w, 1.))**1.5
    separate = (a > 0.) & (b > 0.) & (radius < jnp.maximum(la, lb))
    return jnp.where(separate, length, mean)


def speed(k, length, scale=None):
    """Three-dimensional rms speed, optionally extrapolated below the outer scale."""
    rms = jnp.sqrt(2.*k)
    if scale is None:
        return rms
    ratio = scale/jnp.where(length > 0., length, 1.)
    return rms*jnp.cbrt(jnp.minimum(ratio, 1.))


def decay(model, mass, KL, dt):
    """Exact drag and eddy growth at fixed volume. Lost K becomes heat in U."""
    b = model.decay + model.growth
    if b == 0.:
        return KL, jnp.zeros_like(mass)
    if KL.shape[-1] == 4:
        star, heat = decay(model, mass, KL[:, :2], dt)
        wake, more = decay(model, mass, KL[:, 2:], dt)
        return jnp.column_stack((star, wake)), heat+more
    k, length = fields(mass, KL)
    turnover = dt*jnp.sqrt(2.*k)/jnp.where(length > 0., length, 1.)
    t = jnp.log1p(b*turnover)/b
    exponent = -2.*model.decay*t
    energy = KL[:, 0]*jnp.exp(exponent)
    moment = KL[:, 1]*jnp.exp(exponent + model.growth*t)
    return jnp.stack((energy, moment), axis=-1), -KL[:, 0]*jnp.expm1(exponent)


def adiabatic(KL, density_ratio):
    """Scale each surviving eddy population at fixed entropy and L sqrt(k)."""
    x = jnp.cbrt(density_ratio)
    factors = jnp.column_stack((x*x, x))
    return KL*jnp.tile(factors, KL.shape[1]//2)


def _invariants(mass, volume, KL):
    """Extensive adiabatic invariants Q and Q ρ^(1/3) L."""
    K = energy(KL)
    Q = volume*(K/volume)**.6
    if KL.shape[-1] == 4:
        # Partition one pressure invariant. Two nonlinear Q(K_j) lose
        # turbulent pressure on mixing, even at constant total K/V.
        s = KL*(Q/jnp.where(K > 0., K, 1.))[:, None]
        return s.at[:, 1::2].multiply(jnp.cbrt(mass/volume)[:, None])
    _, length = fields(mass, KL)
    return jnp.stack((Q, Q*jnp.cbrt(mass/volume)*length), axis=-1)


def _transfer(g, mass, inventory, moved):
    """Advect Q, its scale moment B, K and K L with the gas mass flux."""
    y = jnp.column_stack((mass, inventory))/g.volume[:, None]
    Q = inventory[:, ::4]
    scale = inventory[:, 1::4]/jnp.where(Q > 0., Q, 1.)
    y = y.at[:, 2::4].set(scale)
    jump = jnp.diff(y, axis=0)
    # The scale B/Q = ρ^(1/3) L is undefined in a quiet cell.
    active = (Q[:-1] > 0.) & (Q[1:] > 0.)
    jump = jump.at[:, 2::4].set(jnp.where(active, jump[:, 2::4], 0.))
    gradient = jump/jnp.diff(g.center)[:, None]
    a, b = gradient[:-1], gradient[1:]
    slope = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))

    def extrapolate(r):
        face = y+(r-g.center)[:, None]*slope
        face = face.at[:, 2::4].multiply(face[:, 1::4])
        return face[:, 1:]/face[:, :1]

    lo, hi = extrapolate(g.edge[:-1]), extrapolate(g.edge[1:])
    removed = (hi*jnp.maximum(moved[1:, None], 0.)
               - lo*jnp.minimum(moved[:-1, None], 0.))
    safe = jnp.all(removed <= inventory, axis=1, keepdims=True)
    # Keep B/Q within neighboring scales also in the material left behind.
    gap = jnp.pad(jnp.minimum(abs(jump[1:, 2::4]), abs(jump[:-1, 2::4])), ((1, 1), (0, 0)))
    reach = jnp.maximum(g.center-g.edge[:-1], g.edge[1:]-g.center)
    sent = removed[:, ::4]
    safe &= jnp.all(sent*reach[:, None]*abs(slope[:, 2::4]) <= (Q-sent)*gap, axis=1, keepdims=True)
    avg = inventory/mass[:, None]
    lo, hi = jnp.where(safe, lo, avg), jnp.where(safe, hi, avg)
    left = jnp.vstack((lo[0], hi))
    right = jnp.vstack((lo, hi[-1]))
    return moved[:, None]*jnp.where(moved[:, None] >= 0., left, right)


def advect(g, U, KL, flow, dt, next_volume, original=None, *, added_mass=None,
           reservoir=False, faces=False, stages=None, initial_stages=None):
    """Advect adiabatic invariants with RK2 on fixed or moving cells.

    Pass (grid, U, KL) from the start of the step as original in stage 2.
    The returned KL then includes RK averaging. Average the two stages'
    outward transfers and cell work separately. Work includes the change
    of turbulent energy due to numerical mixing in the advection scheme.
    Pass the integrated stage-2 mass source as added_mass to dilute the
    energy without changing the eddy size. Add stirring outside RK.
    Set faces=True for transfer through every face and reservoir=True
    for quiet inflow at both boundaries. With cascade stages, append
    their advected energy fractions to the result. Pair initial_stages
    with original in the second RK step.
    """
    mass = U[:, 0]
    moved = dt*flow
    s = _invariants(mass, g.volume, KL)
    width = KL.shape[-1]
    # Share the donor fallback among populations, preserving pressure
    # across a contact that changes only the origin of the eddies.
    inventories = [jnp.column_stack((s[:, i:i+2], KL[:, i:i+2])) for i in range(0, width, 2)]
    F = _transfer(g, mass, jnp.column_stack(inventories), moved)
    if width == 4:
        F = jnp.column_stack((F[:, :2], F[:, 4:6], F[:, 2:4]+F[:, 6:]))
    if reservoir:
        F = F.at[0].set(jnp.where(moved[0] > 0., 0., F[0]))
        F = F.at[-1].set(jnp.where(moved[-1] < 0., 0., F[-1]))
    weights = s[:, ::2]
    s = s-jnp.diff(F[:, :width], axis=0)
    mass = mass-jnp.diff(moved)
    if original is not None:
        g0, U0, KL0 = original
        m0 = U0[:, 0] if added_mass is None else U0[:, 0]+added_mass
        s0 = _invariants(m0, g0.volume, KL0)
        s = .5*(s+s0)
        mass = .5*(mass+m0)
    Q = energy(s)
    K = next_volume*(Q/next_volume)**(5./3.)
    denom = jnp.where(Q > 0., Q, 1.)
    growth = jnp.cbrt(next_volume/mass)
    if width == 4:
        after = s*(K/denom)[:, None]
        after = after.at[:, 1::2].multiply(growth[:, None])
        K = energy(after)
    else:
        after = inject(K, s[:, 1]/denom*growth)
    change = K-energy(KL)
    if original is not None:
        change += K-energy(KL0)
    flux = F[:, -2:]
    transfer = flux if faces else flux[-1]-flux[0]
    result = after, transfer, change+jnp.diff(flux[:, 0])
    if stages is None:
        return result
    initial = None if original is None else s0[:, ::2, None]*initial_stages
    return (*result, bands.carry(stages, weights, F[:, :width:2], initial))


def pressure_limit(before, after, fraction=0.):
    """Bound the turbulent share of pressure after hydro, returning KL and lost K.

    Supply (grid, U, KL) before and after both stages and the fraction
    of the local source power in eddies. Equal adiabatic indices imply
    a maximum principle for the fraction during hydro. Cooling, heating
    and cloud exchange must be split off before applying this test.
    """
    def internal(g, U):
        return U[:, 2]-U[:, 0]*g.phi-.5*U[:, 1]**2/U[:, 0]

    g0, U0, KL0 = before
    g, U, KL = after
    share = jnp.maximum(energy(KL0)/internal(g0, U0), fraction)
    upper = jax.lax.reduce_window(share, 0., jax.lax.max, (5,), (1,), "SAME")
    K = energy(KL)
    bound = jnp.minimum(K, upper*jnp.maximum(internal(g, U), 0.))
    kept = bound/jnp.where(K > 0., K, 1.)
    if KL.shape[-1] == 4:
        after = kept[:, None]*KL
        return after, K-energy(after)
    return jnp.column_stack((bound, kept*KL[:, 1])), K-bound


def _link_rates(model, g, U, KL, allowed=None, *, carriers=None, separate=False):
    """Thermal energy, eddy scales, conductance and carrier mass rates.

    Carrier moments can specify axial velocity variance. With separate
    rates a source contributes only on faces where it exists on both sides.
    """
    mass = U[:, 0]
    rho = mass/g.volume
    v = U[:, 1]/mass
    internal = U[:, 2]/mass - g.phi - .5*v*v
    k, length = fields(mass, KL)
    heat = internal-k
    if carriers is not None:
        KL = carriers
        k, length = fields(mass, KL)
        internal = heat+k
    active = eligible(rho, (2./3.)*rho*internal, v, None)
    if allowed is not None:
        active &= allowed
    area = g.area[1:-1]
    r = g.edge[1:-1]
    resistance = (r-g.center[:-1])/rho[:-1] + (g.center[1:]-r)/rho[1:]
    density = jnp.minimum(rho[:-1], rho[1:])
    if separate:
        K = KL[:, ::2]
        k = K/mass[:, None]
        length = KL[:, 1::2]/jnp.where(K > 0., K, 1.)
        area, resistance, density = area[:, None], resistance[:, None], density[:, None]
        active = active[:, None]
    rms = jnp.where(active, jnp.sqrt(2.*k), 0.)
    u = jnp.minimum(rms[:-1], rms[1:])
    if not separate and KL.shape[1] == 4:
        u *= _overlap(KL).sum(axis=1)
    link = area*model.mixing*u*.5*(length[:-1]+length[1:])/resistance
    rate = area*u*density/jnp.sqrt(3.)
    return heat, k, length, link, rate


def links(model, g, U, KL, allowed=None):
    """Specific (heat, k, k L), conductance and caps at interior faces."""
    heat, _, _, link, rate = _link_rates(model, g, U, KL, allowed)
    y = jnp.column_stack((heat, total(KL)/U[:, :1]))
    cap = rate[:, None]*jnp.maximum(y[:-1], y[1:])
    return y, link, cap


def powers(model, g, U, KL, allowed=None):
    """Instantaneous signed powers and caps on all faces in the dt → 0 limit."""
    if model.flux_memory:
        raise ValueError("Use flux_memory.powers with the stored flux J")
    y, link, cap = links(model, g, U, KL, allowed)
    jump = -jnp.diff(y, axis=0)
    bound = jnp.where(jump != 0., cap/jnp.where(jump != 0., abs(jump), 1.), jnp.inf)
    rate = jnp.minimum(link, bound.min(axis=1))
    power = rate[:, None]*jump
    return dict(turbulent_blocked=jnp.pad(rate == 0., (1, 1), constant_values=True),
                turbulent_heat_cap=jnp.pad(cap[:, 0], (1, 1)),
                turbulent_k_cap=jnp.pad(cap[:, 1], (1, 1)),
                turbulent_power=jnp.pad(power[:, 0], (1, 1)),
                turbulent_k_power=jnp.pad(power[:, 1], (1, 1)))


def diffuse(model, g, U, KL, dt, allowed=None):
    """Integrated face transfers of heat and K and new eddy inventories."""
    mass = U[:, 0]
    y, link, cap = links(model, g, U, KL, allowed)
    if KL.shape[1] == 4:
        return _shared(KL, mass, y, link, cap, dt)
    _, transfer = bounded.exchange(y, mass, link, cap, dt)
    return transfer[:, :2], KL-jnp.diff(transfer[:, 1:], axis=0)


def step(model, g, U, KL, dt, allowed=None):
    """Return U, KL, integrated face transfers of heat and K, and K dissipated."""
    if model.flux_memory:
        raise ValueError("Use flux_memory.step with the stored flux J")
    mass = U[:, 0]
    if model.mixing == 0.:
        KL, heat = decay(model, mass, KL, dt)
        return U, KL, jnp.zeros((len(U)+1, 2)), heat
    KL, first = decay(model, mass, KL, .5*dt)
    H, KL = diffuse(model, g, U, KL, dt, allowed)
    U = U.at[:, 2].add(-jnp.diff(H.sum(axis=1)))
    KL, last = decay(model, mass, KL, .5*dt)
    return U, KL, H, first+last


def _overlap(KL):
    """Fraction of each driving source present on both sides of a face."""
    K = energy(KL)
    f = KL[:, ::2]/jnp.where(K > 0., K, 1.)[:, None]
    return jnp.minimum(f[:-1], f[1:])


def _shared(KL, mass, y, link, cap, dt):
    """Carry heat and K together. Only eddies present on both sides may cross."""
    both = _overlap(KL)
    active = both.sum(axis=1)
    f = both/jnp.where(active > 0., active, 1.)[:, None]
    # A pure cell inherits positivity from the common solve. In a mixed
    # cell leave at least half of each population even if both faces drain it.
    mixed = (KL[:, 0] > 0.) & (KL[:, 2] > 0.)
    supply = jnp.where(mixed, .25*energy(KL), jnp.inf)
    available = jnp.minimum(supply[:-1], supply[1:])
    limit = available*jnp.where(active > 0., active, 1.)/jnp.where(dt > 0., dt, 1.)
    cap = cap.at[:, 1].set(jnp.minimum(cap[:, 1], limit))
    w = bounded.weights(y, mass, link, cap, dt)
    H = bounded.flux(y[:, :2], mass, w)
    transfer = jnp.pad(f, ((1, 1), (0, 0)))*H[:, 1:]
    K = KL[:, ::2]-jnp.diff(transfer, axis=0)
    # For the length solve, assign auxiliary masses M_j in proportion
    # to final K_j. Then K_j/M_j = k and conductance f_j G transfers
    # precisely f_j H_K. Use it also on K_j L_j to keep L_j bounded.
    total_K = K.sum(axis=1)
    residual = 1.-w*(1./mass[:-1]+1./mass[1:])  # w/(dt G)
    moments = []
    for j in range(2):
        fraction = K[:, j]/jnp.where(total_K > 0., total_K, 1.)
        M = mass*jnp.where(fraction > 0., fraction, 1.)
        shared = w*f[:, j]
        denom = residual+shared*(1./M[:-1]+1./M[1:])
        weight = shared/jnp.where(shared > 0., denom, 1.)
        moment = KL[:, 2*j+1]
        F = bounded.flux((moment/M)[:, None], M, weight)[:, 0]
        moments.append(moment-jnp.diff(F))
    return H, jnp.column_stack((K[:, 0], moments[0], K[:, 1], moments[1]))
