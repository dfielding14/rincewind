"""Release the cloudlets in the J1416+1223 joint fit. See DRIFT.md."""

from math import erf, exp, pi, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from .envelope import HOST, MH, MSYR, PC, POWER, TC, load_hosts
from .fit_envelope import EXAMPLE
from .steady import cooling


def drag(drift, sigma):
    """Mean absolute speed and radial speed times absolute speed."""
    z = abs(drift)
    b = sqrt(2 / pi) * abs(sigma)
    if sigma == 0:
        return z, z * drift
    if z < 0.001 * abs(sigma):
        x = drift / sigma
        return 2 * b * (1 + x * x / 6), drift * b * (8 / 3 + 4 * x * x / 15)
    a = erf(z / (sqrt(2) * abs(sigma)))
    b *= exp(-0.5 * (drift / sigma) ** 2)
    s = sigma**2
    speed = (z + s / z) * a + b
    axial = (z * z + 2 * s - (s / z) ** 2) * a + (z + s / z) * b
    return speed, np.copysign(axial, drift)


def release(
    coords=EXAMPLE,
    *,
    area=1 / 3,
    heat=True,
    packed=0.64,
    rtol=1e-8,
    samples=0,
    log_temp=5.5,
    abundance=None,
    cold_rate=6.0,
    nfrag=10000,
):
    """Evolve the same launch with freely drifting cloudlets until failure.

    area multiplies mass transfer at the warm–cold surface. Setting heat=False
    removes the local capacity cuts but still charges all radiative losses.
    All arrays of length three use the order hot, warm, cold.
    With samples > 0, include a profile at regularly spaced log radii.
    """
    host = load_hosts()[HOST]
    gravity, sfr = host["vcirc"] ** 2, host["sfr"] * MSYR
    z = host["Zcool"] if abundance is None else abundance
    if not (log_temp > 4 and z > 0 and cold_rate >= 0 and nfrag >= 1):
        raise ValueError("Invalid temperatures, abundance, heat loss or cloudlet count")
    r0, tw = 1000 * host["r50_kpc"], TC * 10 ** (log_temp - 4)
    h, c, u, dispersion, radius, exposure, _ = coords
    h, c, exposure = 10**h, 10**c, 10**exposure
    w = 9 * c * TC / tw
    rg0 = 10**radius * exposure
    rc0 = rg0 * (0.1 / nfrag) ** (1 / 3)
    variance = (dispersion * u) ** 2
    power_group = (w + c) * (0.5 * u * u + 2.5 * variance) + 2.5 * (w * tw + c * TC)
    th = (POWER - power_group) / (h * (2.5 + 5 / 6 * 1.5**2))
    if (
        th <= tw
        or not 0 < exposure <= 1
        or u <= 0
        or dispersion < 0
        or area < 0
        or not 0.1 < packed <= 1.0
        or not np.isfinite([*coords, area]).all()
    ):
        raise ValueError("Invalid three-stream launch")
    v = 1.5 * sqrt(5 * th / 3)
    start = np.zeros(19)
    start[:12] = [h, w, c, v, u, u, th, variance, variance, 2.0, z, z]
    p0 = h * th / v + (w * tw + c * TC) / u
    logt, logn, table, _, _ = cooling()
    rates = RegularGridInterpolator((logt, logn), table)

    def evaluate(x, y):
        mass, speed, metal = y[:3], y[3:6], y[9:12]
        theta = np.array([y[6], tw, TC])
        # An intermediate Runge–Kutta stage can overshoot a termination
        # point. Force a step reduction before evaluating the loss table.
        if not np.all(np.isfinite(y[:12])) or min(y[:7]) <= 0 or min(metal) <= 0:
            return np.full_like(y, np.nan), {"invalid": -1.0}, None, None
        s = np.r_[0.0, np.maximum(0.0, y[7:9])]
        sigma = np.sqrt(s)
        r = r0 * exp(x)
        scaled = mass * theta / speed
        P = sum(scaled)
        fill = scaled / P
        nh = sfr * P / (4 * pi * (r * PC) ** 2 * MH * 1e5 * theta)
        ratio = exp(2 * x) * p0 / P
        rg = rg0 * np.cbrt(ratio * speed[1] * sum(scaled[1:]) / (w * tw + c * TC))
        rc = rc0 * np.cbrt(ratio * mass[2] / c)
        hits = 0.75 * r * (fill[1] + fill[2]) / rg

        # Two unmixed phases and the two interfaces. Use the same loss table.
        def pair(t):
            return np.r_[t[:2], np.sqrt(t[:2] * t[1:])]

        t = np.clip(4 + np.log10(pair(theta) / TC), logt[0], logt[-1])
        n = np.clip(np.log10(pair(nh)), logn[0], logn[-1])
        hhe, heavy = rates(np.column_stack((t, n))).T
        loss = np.maximum(0.0, hhe + pair(metal) * heavy)
        factor = mass * r * PC * nh / (MH * 1e15 * speed)
        Ha = 3.56e-25 / 0.93
        rad = factor * np.array([loss[0], loss[1], cold_rate * Ha])

        # Neighboring parcels have correlated velocity fluctuations.
        d = speed[:2] - speed[1:]
        ds = sigma[:2] - sigma[1:]
        mean, axial = np.asarray([drag(a, b) for a, b in zip(d, ds)]).T
        A = np.array([exposure * hits, 0.75 * r * fill[2] / rc]) * P / theta[:2]
        F, damp = A * axial / 4, A * mean
        drag_heat = F * d + damp * ds**2
        vt = 0.1 * mean
        coeff = 4 * np.array([0.03, area]) * A * np.sqrt(theta[:2] / theta[1:])
        cross = np.array([rg, rc]) * PC * nh[1:] * loss[2:] / (1.5 * MH * theta[:2] * 1e15)
        shed = coeff * vt
        pickup = coeff * np.minimum(np.sqrt(vt * cross), (cross * vt**3) ** 0.25)
        latent = 2.5 * (theta[:2] - theta[1:])
        kinetic = 0.5 * (d * d + 3 * ds**2)
        mix = pickup * (latent + kinetic)
        evaporation = shed * (latent - kinetic)

        # Net mass, abundance, impulse and random power of each stream.
        def transfer(outer, inner):
            return np.array([outer[0], outer[1] + inner[0], inner[1]])

        M = transfer(shed - pickup, pickup - shed)
        Z = transfer(shed * np.diff(metal), -pickup * np.diff(metal)) / mass
        force = transfer(-shed * d - F, pickup * d + F)
        collisions = 1.6 / sqrt(pi) * hits / speed[1] * mass * s * sigma
        work = sigma * transfer(-(3 * shed + damp) * ds, (3 * pickup + damp) * ds) - collisions
        stir = 0.05 * drag_heat[0]
        work[1:] += stir * mass[1:] / sum(mass[1:])

        # Log speed derivatives are a + b times the pressure slope.
        denom = speed**2 - 5 * s / 3
        a = (10 * s / 3 - gravity + (speed * force - M * s - 2 * work / 3) / mass) / denom
        b = -theta / denom
        t0 = (sum(drag_heat - evaporation) - stir - sum(rad)) / (2.5 * mass[0])
        t1 = mass @ theta / (2.5 * mass[0])
        branch = 1 + fill @ b - fill[0] * t1 / theta[0]
        slope = (-2 + fill @ (M / mass - a) + fill[0] * t0 / theta[0]) / branch
        dv = a + b * slope
        variance_rate = 2 / 3 * (work / mass - s * (2 + dv))

        # Record independent integrals for impulse and power, and flight times.
        sink = gravity * sum(mass) + sum(rad + collisions) + sum(mix)
        impulse = 2 * (P + mass @ (s / speed)) - gravity * sum(mass / speed)
        light = Ha * (factor[2] + factor[1] * (TC / tw) ** 0.9) * sfr * 1e-31
        upper = 3.56e-25 * (1 / 0.75 / 0.62 / 2) ** 2 * sum(factor[1:]) * sfr * 1e-31
        dy = np.r_[
            M,
            speed * dv,
            t0 + t1 * slope,
            variance_rate[1:],
            Z,
            sink,
            impulse,
            r / speed[1:],
            r * d[1] / (rg * speed[2]),
            light,
            upper,
        ]

        cold_heat = rad[2] - mass[2] * TC * slope
        warm_heat = cold_heat + rad[1] + evaporation[1] - mass[1] * tw * slope - drag_heat[1]
        capacity = 6 * A * theta[:2] ** 1.5 + drag_heat
        demand = np.array([warm_heat, cold_heat])
        capacity[0] -= stir

        gaps = dict(
            travel=2 - abs(y[16]),
            variance=min(y[7:9]) + 1.0e-6,
            packing=packed - fill[2] / sum(fill[1:]),
            filling=0.10 - sum(fill[1:]),
            remaining=min(mass / start[:3]) - 0.01,
            branch=min(
                branch - 0.005,
                min(denom / speed**2) - 0.01,
                theta[0] / tw - 1,
                speed[0] ** 2 / (5 * theta[0] / 3) - 1.01,
            ),
        )
        if heat:
            gaps.update(
                heat=1 - max(demand / capacity), pressure=-slope, excess=min(demand / capacity)
            )
        balances = np.array(
            [
                sum(mass),
                mass @ metal,
                mass @ (speed + s / speed) + P - y[13],
                mass @ (0.5 * speed**2 + 2.5 * (s + theta)) + y[12],
            ]
        )
        return dy, gaps, balances, rg

    def stop(x, y):
        return min(evaluate(x, y)[1].values())

    stop.terminal = True
    separated = False
    if stop(0, start) <= 0:
        end, finish, lag = 0.0, start, 0.0
    else:
        result = solve_ivp(
            lambda x, y: evaluate(x, y)[0],
            (0, np.log(10)),
            start,
            events=stop,
            rtol=rtol,
            atol=rtol * 1e-4,
            first_step=1e-9,
            method="DOP853",
            dense_output=True,
        )
        if not result.success:
            raise RuntimeError(result.message)
        end, finish = result.t[-1], result.y[:, -1]
        # Compare co-launched centers at the same flight time.
        def separation(x):
            p = result.sol(x)
            flight = min(p[14:16])

            def position(i):
                if p[i] == flight:
                    return x
                return brentq(lambda a: result.sol(a)[i] - flight, 0, x, xtol=1e-15)

            warm, cold = position(14), position(15)
            sphere = evaluate(warm, result.sol(warm))[3]
            return r0 * exp(cold) * np.expm1(warm - cold) / sphere

        lo, lag = 0.0, 0.0
        for hi in result.t[1:]:
            lag = separation(hi)
            if abs(lag) >= 1:
                end = brentq(lambda a: abs(separation(a)) - 1, lo, hi, xtol=1e-15)
                finish, lag, separated = result.sol(end), separation(end), True
                break
            lo = hi
    _, gaps, totals, _ = evaluate(end, finish)
    reason = min(gaps, key=gaps.get) if end < np.log(10) else "extent"
    out = dict(
        stop="separation" if separated else reason,
        distance_pc=r0 * np.expm1(end),
        lag=lag,
        mass=finish[:3],
        speed=finish[3:6],
        light_41=finish[17],
        upper_41=finish[18],
        error=totals / evaluate(0, start)[2] - 1,
    )
    if samples:
        x = np.linspace(0, end, samples)
        y = result.sol(x) if end > 0 else np.repeat(start[:, None], samples, axis=1)
        out["profile"] = dict(
            radius_pc=r0 * np.exp(x),
            mass=y[:3],
            speed=y[3:6],
            theta_hot=y[6],
            temp_w=10.0**log_temp,
            variance=y[7:9],
            metal=y[9:12],
            upper_41=y[18],
        )
    return out


if __name__ == "__main__":
    for area in (1 / 3, 0.03, 0.0):
        for heat in (True, False):
            print(area, heat, release(area=area, heat=heat))
