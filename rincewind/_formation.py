"""How quickly does a newly exposed cloud surface transmit wind material?"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class Surface:
    """Instantaneous layer in physical units, ordered from cloud to wind."""

    age: float
    mass: np.ndarray
    velocity: np.ndarray        # tangential, relative to the cloud
    origin: np.ndarray          # wind fraction
    energy: np.ndarray          # excess enthalpy plus tangential kinetic energy, per gram
    density: np.ndarray
    temperature: np.ndarray
    light: np.ndarray           # escaping power per zone, optically thin
    rates: dict
    totals: dict
    checks: dict


def _solve(matrix, rhs):
    return solve_banded((1, 1), matrix, rhs, check_finite=False)


def _transport(dm, diffusivity, influx, dt):
    """Implicit inward advection and diffusion in mass coordinates."""
    # The steady flux across each face is influx*right + d*(right-left).
    distance = np.divide(.5*dm, diffusivity, out=np.full_like(dm, np.inf),
                         where=diffusivity > 0.)
    distance[1:] += distance[:-1]
    if influx == 0.:
        d = 1./distance
    else:
        pe = influx*distance
        d = influx*np.exp(-pe)/(-np.expm1(-pe))
    c = dt/dm
    matrix = np.zeros((3, len(dm)))
    matrix[0, 1:] = -c[:-1]*(influx+d[1:])
    matrix[1] = 1.+c*(influx+d+np.r_[d[1:], 0.])
    matrix[2, :-1] = -c[1:]*d[1:]
    return matrix, d


def _cool(matrix, rhs, e, loss, at_cloud, dt):
    """Limit the cooling wherever it would draw on the cloud's own enthalpy."""
    offset = np.minimum(at_cloud, loss)
    slope = np.divide(loss-offset, e, out=np.zeros_like(e), where=e > 0.)
    matrix = matrix.copy()
    matrix[1] += dt*slope
    source = rhs-dt*offset
    heat = _solve(matrix, source)
    pinned = heat < 0.
    if not np.any(pinned):
        return heat, offset+slope*heat

    # Set negative zones to zero. Free any that now have enough heat.
    # The inverse of the remaining transport matrix is nonnegative.
    while True:
        a = matrix.copy()
        a[1, pinned] = 1.
        a[0, 1:][pinned[:-1]] = 0.
        a[2, :-1][pinned[1:]] = 0.
        heat = np.maximum(0., _solve(a, np.where(pinned, 0., source)))

        heat[pinned] = 0.
        available = rhs.copy()
        available[1:] -= matrix[2, :-1]*heat[:-1]
        available[:-1] -= matrix[0, 1:]*heat[1:]
        free = pinned & (available > dt*offset)
        if not np.any(free):
            return heat, np.where(pinned, available/dt, offset+slope*heat)
        pinned &= ~free


def _step(dm, previous, K, loss, at_cloud, k, f, u, dt, entry=1.):
    """Advance tangential velocity, wind origin and excess enthalpy together."""
    y, z, cloud, e = previous
    a, d = _transport(dm, K, u, dt)
    feed = dt*u/dm[-1]
    rhs = y.copy()
    rhs[-1] += feed
    Y = _solve(a, rhs)

    # Inward material at u/f samples the surface composition. The
    # returning material contains no newly supplied wind.
    out = u+d[0]
    returning = u*(1.-f)*d[0]/(u+f*d[0]) if u > 0. else 0.
    collect = u+returning
    mix = a.copy()
    mix[1, 0] = 1.+dt/dm[0]*(collect+d[1])
    # Evolve both labels with one factorization. In almost pure wind
    # the small cloud fraction would be lost by subtracting Z from 1.
    rhs = np.column_stack((z, cloud))
    rhs[-1, 0] += feed
    rhs[0, 1] += dt*returning/dm[0]
    Z, C = _solve(mix, rhs).T

    # The same transport acts on H = e + k y². Expand the kinetic
    # terms in differences to keep the irreversible heating positive.
    release = (Y-y)**2
    release[1:] -= a[2, :-1]*np.diff(Y)**2
    release[:-1] -= a[0, 1:]*np.diff(Y)**2
    release[-1] += entry*feed*(1.-Y[-1])**2
    release[0] += dt*d[0]*Y[0]**2/dm[0]
    rhs = e + k*release
    rhs[-1] += (1.-k)*feed

    E, L = _cool(a, rhs, e, loss, at_cloud, dt)
    incoming = np.array([u, out*Y[0], collect*Z[0],
                         out*(E[0]+k*Y[0]**2), dm @ L])
    return np.array([Y, Z, C, E]), incoming, d, L


def _tests(state, d, rates, density, variance, slip, flux):
    """Infer required turbulent correlations from fluxes at zone centers."""
    y, z, cloud, _ = state
    u = rates[0]

    def diffusion(x, rest, lower):
        slope = np.where(x[1:]+x[:-1] > 1., -np.diff(rest), np.diff(x))
        left = np.r_[lower-u*x[0], d[1:]*slope]
        right = np.r_[(u+d[1:])*slope, u*rest[-1]]
        return (.5*(left+right))*flux/density

    def ratio(a, b):
        bad = np.where(a == 0., 0., np.inf)
        return np.divide(np.abs(a), b, out=bad, where=b > 0.).max()

    return dict(correlation=ratio(slip*diffusion(y, 1.-y, rates[1]), variance),
                origin=ratio(diffusion(z, cloud, rates[2]), np.sqrt(variance*z*cloud)))


def evolve(ages, properties, *, rate, flux, mass, energy, slip, hot_density,
           time, marker, cells, step, supply, entry=1.):
    """Feed an all-cloud slab. Time and mass/uptake have the same units."""
    ages = np.asarray(ages, float)
    if (ages.ndim != 1 or not ages.size or not np.isfinite(ages).all()
            or ages[0] <= 0. or np.any(np.diff(ages) <= 0.)):
        raise ValueError("Supply a series of increasing positive ages")

    if (not isinstance(cells, (int, np.integer)) or cells < 4 or
            not 0. < step <= 1. or not 0. < time < np.inf):
        raise ValueError("Check cells, step and diffusion time")
    dm = (mass/rate) * np.diff(np.linspace(0., 1., cells+1)**1.5)[::-1]
    k = .5*slip**2/energy
    if not 0. <= k < 1. or not 0. < marker <= 1.:
        raise ValueError("Check donor enthalpies and marker fraction")
    if not 0. <= entry <= 1.:
        raise ValueError("Choose the entry heating fraction in [0, 1]")

    def account(x, braking):
        return dict(incoming=rate*x[0], momentum=rate*slip*x[1], captured=rate*x[2],
                    heat=rate*energy*x[3], light=rate*energy*x[4],
                    external=rate*energy*(1.-entry)*braking)

    state = np.zeros((4, cells))
    state[2] = 1.
    total = np.zeros(5)
    T, r, variance, loss = properties(state[0], state[-1])
    at_cloud = loss/(r*energy)
    t = 0.
    delivery_limit = 0.
    brakes = 0.

    for age in ages:
        while t < age:
            dt = min(age-t, step*(t+.01*ages[0]))
            if t+dt <= t:
                raise ArithmeticError("Time step too short")
            u = 1. if supply is None else float(supply(t+.5*dt))
            if not 0. <= u < np.inf:
                raise ValueError("Supply a finite nonnegative rate multiplier")
            K = time*(r/hot_density)*(1.-state[0])**2
            state, current, d, L = _step(dm, state, K, loss/(r*energy), at_cloud,
                                         k, marker, u, dt, entry)
            braking = k*u*(1.-state[0, -1])**2
            brakes += dt*braking
            total += dt*current
            # Infinitely fast mixing maximizes cumulative delivery.
            entered = dt*u
            delivery_limit += entered*(total[0]-delivery_limit)/(marker*mass/rate+entered)
            t += dt
            T, r, variance, loss = properties(state[0], state[-1])

        y, z, cloud, e = state
        z = np.where(z > .5, 1.-cloud, z)
        H = e+k*y**2
        stored = np.array([y, z, H]) @ dm
        residual = stored + total[1:4] + [0., 0., total[4]+(1.-entry)*brakes] - total[0]
        checks = _tests(state, d, current, r, variance, slip, flux)
        checks["budget"] = np.max(abs(residual))/max(total[0], np.finfo(float).tiny)
        checks["cooling_error"] = dm @ np.where(e > 0., abs(L-loss/(r*energy)), 0.)
        checks["width"] = flux*(dm @ (1./r))
        D = time*(flux/hot_density)*(flux/r)*(1.-y)**2
        infinite = np.where(D > 0., np.inf, 0.)
        length = np.divide(D, np.sqrt(variance), out=infinite, where=variance > 0.)
        checks["eddy_length"] = length.max()/checks["width"]
        checks["floor_light"] = dm @ np.where(e == 0., L, 0.)
        checks["delivery_limit"] = rate*delivery_limit
        checks["entry_fraction"] = brakes/(k*total[0]) if k*total[0] > 0. else 0.
        if not np.isfinite(checks["budget"]) or checks["budget"] > 1.e-6:
            raise ArithmeticError("Unresolved energy or mass transfer. Try a smaller step")
        yield Surface(age, rate*dm, slip*y, z, energy*H, r, T,
                      rate*energy*dm*L, account(current, braking), account(total, brakes), checks)
