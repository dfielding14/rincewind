"""Shock-confined heat mixing at a wind contact. See docs/turbulence.md."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import eddy, entrainment, filtered_rt, radial
from .physics import GAMMA

# Older archives and numbered checkpoint claims have only these first six.
BASE_FIELDS = 6


class Turbulence(NamedTuple):
    """Coefficients for the variance, optional eddy length and heat flux."""

    seed: float = 1.18e-5
    growth: float = 1.2
    decay: float = 1.
    mixing: float = .102
    max_mach: float = .3
    initial_mach: float = 0.
    rt_scale: float = 0.
    length_growth: float = 0.
    length_min: float = .003
    length_max: float = .3
    entrainment: float = 0.

    def parameters(self):
        """Keep the archive and claim format unchanged for the local model."""
        if self[BASE_FIELDS:] == Turbulence()[BASE_FIELDS:]:
            return self[:BASE_FIELDS]
        return tuple(self)


def model_for(option):
    """Normalize solver options, including the list stored by a checkpoint claim."""
    if option is None or option is False:
        return None
    if option is True:
        option = Turbulence()
    if isinstance(option, list) and len(option) in (BASE_FIELDS, len(Turbulence._fields)):
        option = Turbulence(*option)
    if not isinstance(option, Turbulence):
        raise ValueError("Set turbulence to True or a Turbulence configuration")
    if not (np.all(np.isfinite(option)) and min(option) >= 0 and
            0 < option.max_mach <= 1. and option.initial_mach <= option.max_mach):
        raise ValueError("Use nonnegative finite turbulence parameters and 0 <= initial_mach <= max_mach <= 1, max_mach > 0")
    if not 0 < option.length_min <= option.length_max <= 1.:
        raise ValueError("Require 0 < length_min <= length_max <= 1")
    return option


def eligible(rho, p, v, wind):
    """Cells connected to the wind contact, strictly inside two compressions.

    Work in velocity differences, including for retreating shocks. With no
    wind tracer (isolated transport tests), only the local shock guard applies.
    """
    sound = jnp.sqrt(GAMMA*p/rho)
    dp, drho = jnp.diff(p), jnp.diff(rho)
    # The less dense side is upstream at a compressive shock. Normalizing by
    # the cold shell sound speed instead can misidentify its cooling edge.
    incoming = jnp.where(drho > 0., sound[:-1], sound[1:])
    dv = -jnp.diff(v)
    drop = dv/incoming
    compress = (drop > .025) & (abs(dp) > .025*jnp.minimum(p[1:], p[:-1])) & (dp*drho > 0.)
    # Also veto strong converging flow if cooling has erased the pressure jump.
    shock = compress | (drop > .25)
    # Mask two cells on either side of every suspect face.
    bad = jnp.pad(shock, (1, 0)) | jnp.pad(shock, (0, 1))
    bad |= jnp.pad(bad[:-1], (1, 0)) | jnp.pad(bad[1:], (0, 1))
    if wind is None:
        return ~bad

    i = jnp.arange(len(rho))
    face = i[1:]
    contact = jnp.where((wind[:-1] >= .5) & (wind[1:] < .5), face, 0).max()
    # Demand two resolved, correctly oriented shocks. Check a wider stencil
    # for a supersonic incoming stream in the shock frame using mass balance.
    left, right = jnp.maximum(face-2, 0), jnp.minimum(face+1, len(rho)-1)
    reverse = face < contact
    pre = jnp.where(reverse, left, right)
    post = jnp.where(reverse, right, left)
    jump = v[left]-v[right]
    same_material = (wind[pre] >= .5) == reverse
    same_material &= (wind[post] >= .5) == reverse
    # A smooth isentropic compression can pass the Mach and jump tests.
    # Require a peak carrying a substantial fraction of the compression
    # in a five-face stencil and a change in entropy (either sign for cooling).
    total = jax.lax.reduce_window(jnp.maximum(dv, 0.), 0., jax.lax.add, (5,), (1,), "SAME")
    peak = (dv > jnp.pad(dv[:-1], (1, 0))) & (dv >= jnp.pad(dv[1:], (0, 1)))
    localized = peak & (dv > .3*total) & (face >= 3) & (face <= len(rho)-3)
    dlogK = jnp.log(p[post]/p[pre]) - GAMMA*jnp.log(rho[post]/rho[pre])
    resolved = (shock & localized & (abs(dlogK) > 1.e-4) & same_material &
                (rho[post] > 1.08*rho[pre]) & (p[post] > 1.08*p[pre]) &
                (rho[post]*jump > sound[pre]*(rho[post]-rho[pre])))
    bracket = jnp.any(resolved & reverse) & jnp.any(resolved & ~reverse)

    # Stop at the FIRST local veto, even with multiple detached shocks.
    # Suppress unrecognized fast streams in the frame of the contact.
    contact_v = .5*(v[contact-1]+v[contact])
    bad |= abs(v-contact_v) >= sound
    lo = jnp.where(bad & (i < contact), i, -1).max()
    hi = jnp.where(bad & (i >= contact), i, len(rho)).min()
    return bracket & (lo < contact-1) & (hi > contact) & (i > lo) & (i < hi)


def growth_rate(rho, p, X, centers, active, model, L=None):
    """Local or filtered RT frequency, capped by the eddy acoustic frequency."""
    if L is None:
        length = centers*jnp.sqrt(jnp.maximum(X, model.seed))
    else:
        length = eddy.length(L, centers, model)
    dp = jnp.diff(p)
    # Roundoff in P = rho T must not seed an isobaric contact.
    dp = jnp.where(abs(dp) > 8*jnp.finfo(p.dtype).eps*(p[1:]+p[:-1]), dp, 0.)
    if model.rt_scale:
        rate = filtered_rt.frequency(rho, dp, centers, active, model.rt_scale)
    else:
        root = jnp.sqrt(jnp.maximum(0., -dp*jnp.diff(rho)))/jnp.diff(centers)
        root = jnp.where(active[:-1] & active[1:], root, 0.)
        rate = .5*(jnp.pad(root, (1, 0)) + jnp.pad(root, (0, 1)))/rho
    # Unresolved gradients must not drive the largest eddies faster than
    # their acoustic crossing time. The seed sets a minimum scale at X = 0.
    return jnp.minimum(rate, jnp.sqrt(GAMMA*p/rho)/jnp.maximum(length, 1.e-30))


def evolve(X, T, rho, centers, active, dt, model):
    """One-equation decay and bounded logistic growth at frozen RT frequency."""
    rate = growth_rate(rho, rho*T, X, centers, active, model)
    decay = jnp.exp(-.5*dt*model.decay*jnp.sqrt(GAMMA*T)/centers)
    return eddy.production(X*decay, rate, dt, model)*decay


def _links(T, rho, X, edges, centers, active, model, L, cooling, geometry=None):
    """Conductances and maximum fluxes for heat and each advected scalar."""
    r = edges[1:-1]
    area = 4*jnp.pi*r**2 if geometry is None else geometry.area(r, jnp)
    # A turbulent cell can entrain quiet gas within the eligible layer.
    variance = .5*(X[:-1]+X[1:])
    speed = jnp.sqrt(GAMMA*jnp.minimum(T[:-1], T[1:])*variance)
    speed = jnp.where(active[:-1] & active[1:], speed, 0.)
    if L is None:
        length = r*jnp.sqrt(variance)
        D = model.mixing*r*speed*jnp.sqrt(variance)
    else:
        ell = eddy.length(L, centers, model)
        length = .5*(ell[:-1]+ell[1:])
        D = model.mixing*length*speed
    resistance = (r-centers[:-1])/rho[:-1] + (centers[1:]-r)/rho[1:]
    base = area*D/resistance

    def limit(y, cap):
        jump = abs(jnp.diff(y))
        return jnp.where(jump > 0., jnp.minimum(base, cap/jnp.maximum(jump, 1.e-100)), base), cap

    def scalar(y):
        cap = area*speed*jnp.minimum(rho[:-1], rho[1:])*jnp.maximum(y[:-1], y[1:])
        return limit(y, cap)

    if model.entrainment:
        link, cap, u_ent, da = entrainment.heat_links(T, rho, speed, length, area, base, model, cooling)
        heat = link, cap
        extra = dict(turbulent_entrainment_speed=u_ent, turbulent_damkohler=da)
    else:
        p = T*rho
        heat = limit(T, area*speed*jnp.minimum(p[:-1], p[1:]))
        extra = {}
    return heat, scalar(X), None if L is None else scalar(L), extra


def links(T, rho, X, edges, centers, active, model, L=None, cooling=None, *, geometry=None):
    """Heat and variance links and their flux bounds on interior faces."""
    heat, scalar, _, _ = _links(T, rho, X, edges, centers, active, model, L, cooling, geometry)
    return *heat, *scalar


def exchange(y, capacity, link, cap, dt, maximum=None):
    """Conservative backward Euler for frozen links, solved for face transfers.

    Solve for H = dt*link*(y'_L-y'_R), with C y' = C y - diff(H).
    Scaling each row to unit diagonal keeps very large conductances out
    of the matrix. Uniform y and blocked links give exact zeros.
    If clipping creates a new extremum in a connected interval, further
    limit its transfers to convex pairwise averages. This fallback stops
    exchange across initially flat faces for this step.
    """
    left, right = capacity[:-1], capacity[1:]
    reduced = left*right/(left+right)
    b = dt*link
    weight = reduced*(b/(b+reduced))
    lo = (-weight/left).at[0].set(0.)
    hi = (-weight/right).at[-1].set(0.)
    H = jax.lax.linalg.tridiagonal_solve(lo, jnp.ones_like(weight), hi, (-weight*jnp.diff(y))[:, None])[:, 0]
    # Neighboring links can steepen an initially flat gradient. Reimpose
    # the speed bound and allow each face at most half the donor inventory.
    export = .5*capacity*y
    plus = jnp.minimum(dt*cap, export[:-1])
    minus = jnp.minimum(dt*cap, export[1:])
    if maximum is not None:
        room = .5*capacity*jnp.maximum(maximum-y, 0.)
        plus = jnp.minimum(plus, room[1:])
        minus = jnp.minimum(minus, room[:-1])
    clipped = jnp.clip(H, -minus, plus)

    def check_extrema():
        # Shortening the inflow without shortening the outflow can cool a
        # cell below the layer minimum. Blocked faces isolate the ranges.
        after = y-jnp.diff(jnp.pad(clipped, (1, 1)))/capacity
        group = jnp.pad(jnp.cumsum((link == 0.) | (cap == 0.), dtype=jnp.int32), (1, 0))
        values = jnp.column_stack((y, -y, after, -after))
        extrema = jax.ops.segment_min(values, group, len(y), indices_are_sorted=True)
        low, neg_high, new_low, new_neg_high = extrema[group[:-1]].T
        tol = 8*jnp.finfo(after.dtype).eps
        outside = (new_low < low-tol*abs(low)) | (new_neg_high < neg_high-tol*abs(neg_high))
        # Each neighbor gets weight at most 1/2. Shrinking only the face
        # transfers preserves the inventory, flux caps and scalar bounds.
        bound = -.5*jnp.minimum(left, right)*jnp.diff(y)
        safe = jnp.clip(clipped, jnp.minimum(0., bound), jnp.maximum(0., bound))
        return jnp.where(outside, safe, clipped)

    limited = jax.lax.cond(jnp.any(clipped != H), check_extrema, lambda: clipped)
    H = jnp.pad(limited, (1, 1))
    return y-jnp.diff(H)/capacity, H


def mix(T, rho, v, X, mass, edges, centers, dt, model, wind=None, L=None, cooling=None, *, geometry=None):
    """Return temperature, variance, integrated face heat and (if evolved) L."""
    if bool(model.length_growth) != (L is not None):
        raise ValueError("Supply the eddy length state L exactly when length_growth is positive")
    active = eligible(rho, rho*T, v, wind)

    def source(X, L, T):
        if L is None:
            return evolve(X, T, rho, centers, active, .5*dt, model), None
        rate = growth_rate(rho, rho*T, X, centers, active, model, L)
        return eddy.evolve(X, L, T, centers, active, rate, .5*dt, model)

    X, L = source(X, L, T)
    heat, scalar, length, _ = _links(T, rho, X, edges, centers, active, model, L, cooling, geometry)
    final, H = exchange(T, mass/(GAMMA-1), *heat, dt)
    X, _ = exchange(X, mass, *scalar, dt, model.max_mach**2)
    if L is not None:
        L, _ = exchange(L, mass, *length, dt)
    X, L = source(X, L, final)
    return (final, X, H) if L is None else (final, X, H, L)


def advected(mass_flux, X, reservoir):
    """Conservative donor-cell transport with the ALE Riemann mass flux."""
    left = jnp.concatenate((X[:1], X))
    outer = X[-1:] if reservoir is None else jnp.zeros_like(X[-1:])
    right = jnp.concatenate((X, outer))
    return mass_flux*jnp.where(mass_flux >= 0., left, right)


def diagnostics(T, rho, v, X, edges, centers, model, wind=None, L=None, cooling=None, *, geometry=None):
    """Instantaneous variance, nominal D, RT frequency and allowed face powers."""
    if bool(model.length_growth) != (L is not None):
        raise ValueError("Supply the eddy length state L exactly when length_growth is positive")
    active = eligible(rho, rho*T, v, wind)
    (heat, cap), _, _, extra = _links(T, rho, X, edges, centers, active, model, L, cooling, geometry)
    extra = {key: jnp.pad(value, (1, 1)) for key, value in extra.items()}
    if L is None:
        length = centers*jnp.sqrt(X)
        D = model.mixing*centers*jnp.sqrt(GAMMA*T)*X
    else:
        length = eddy.length(L, centers, model)
        D = model.mixing*length*jnp.sqrt(GAMMA*T*X)
        extra["turbulent_length_state"] = L
    return dict(turbulent_mach2=X, turbulent_diffusivity=D, turbulent_length=length,
                turbulent_growth_rate=growth_rate(rho, rho*T, X, centers, active, model, L),
                turbulent_blocked=~jnp.pad(active[1:] & active[:-1], (1, 1)),
                turbulent_conductance=jnp.pad(heat, (1, 1)),
                turbulent_heat_cap=jnp.pad(cap, (1, 1)),
                turbulent_power=jnp.pad(-heat*jnp.diff(T), (1, 1)), **extra)


def initial(state, src, radius, model):
    """Append the mass-weighted turbulent fields. New wind has zero variance."""
    mass = state.U[:, 0]
    scalars = [mass*model.initial_mach**2]
    if model.length_growth:
        fraction = np.clip(model.initial_mach, model.length_min, model.length_max) if model.initial_mach else 0.
        scalars.append(mass*radius*fraction)
    state = state._replace(U=jnp.column_stack((state.U, *scalars)), out=jnp.zeros(4+len(scalars)))
    return state, jnp.pad(src, ((0, 0), (0, len(scalars))))


_diagnose = jax.jit(diagnostics, static_argnames=("model", "cooling", "geometry"))


def snapshot(state, q, model, cooling, geometry):
    """Recover Mach variance and any evolved length from their cell integrals."""
    rho, v, p, wind = q.T
    X = state.U[:, 4]/state.U[:, 0]
    L = state.U[:, 5]/state.U[:, 0] if model.length_growth else None
    result = _diagnose(p/rho, rho, v, X, state.x, radial.centers(state.x, geometry), model, wind,
                       L, cooling if model.entrainment else None, geometry=geometry)
    result["turbulent_outward"] = state.out[4]
    if model.length_growth:
        result["turbulent_length_outward"] = state.out[5]
    return jax.device_get(result)
