"""Spherical atmosphere and thermal sources. T = P/rho in code units."""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_bvp

GAMMA = 5. / 3.


def potential(r, vc, rt):
    """Truncated singular isothermal sphere, Phi(infinity) = 0. Require r > 0."""
    if isinstance(vc, (float, int)) and vc == 0.:
        return jnp.zeros_like(r, dtype=float)
    return vc**2 * (jnp.log(jnp.minimum(r / rt, 1.)) - rt / jnp.maximum(r, rt))


class Cooling:
    """Positive log-linear table. Cut off at the first T and extend the last slope."""

    def __init__(self, temperature, rate):
        t, f = np.asarray(temperature, float), np.asarray(rate, float)
        if (t.ndim != 1 or t.shape != f.shape or len(t) < 2 or not np.all(np.diff(t) > 0)
                or not np.all((t > 0) & (f > 0) & np.isfinite(t) & np.isfinite(f))):
            raise ValueError("Need increasing positive temperatures and positive finite cooling rates")
        self.t, self.rate = t, f
        self.slope = np.diff(np.log(f)) / np.diff(np.log(t))

    @classmethod
    def power_law(cls, amplitude, exponent, cutoff):
        t = np.array([cutoff, 2. * cutoff], dtype=float)
        return cls(t, amplitude * t**float(exponent))

    def __call__(self, temperature):
        """Lambda for the steady-state calculation."""
        return np.where(temperature > self.t[0], self.rate_at(temperature, np), 0.)

    def rate_at(self, temperature, xp=jnp):
        """Positive cooling-side rate for mesh length estimates."""
        t, rates, slopes = map(xp.asarray, (self.t, self.rate, self.slope))
        i = xp.clip(xp.searchsorted(t, temperature)-1, 0, len(slopes)-1)
        return rates[i]*(xp.maximum(temperature, t[0])/t[i])**slopes[i]

    def cooled(self, temperature, rho, dt):
        """Integrate dT/dt = -(gamma-1) rho Lambda(T) exactly across table breaks."""
        knots, rates, slopes = map(jnp.asarray, (self.t[:-1], self.rate[:-1], self.slope))

        def segment(state):
            t, remaining = state
            i = jnp.maximum(jnp.searchsorted(knots, t, side="left") - 1, 0)
            low, a = knots[i], 1. - slopes[i]
            # Work downward from T to avoid subtracting nearly equal cooling times.
            y = jnp.log(jnp.maximum(t / low, 1.))
            tau = low / rates[i] * jnp.exp(a * y)
            crossing = tau * jnp.where(a == 0., y, -jnp.expm1(-a * y) / a)
            fraction = jnp.minimum(remaining, crossing) / tau
            change = jnp.where(a == 0., -fraction, jnp.log1p(-a * fraction) / a)
            new = jnp.where(remaining >= crossing, low, t * jnp.exp(change))
            return jnp.minimum(t, new), jnp.maximum(0., remaining - crossing)

        state = jnp.broadcast_arrays(jnp.asarray(temperature, float), (GAMMA - 1) * rho * dt)
        if len(self.slope) == 1:
            if self.slope[0] == 0.:
                t, amount = state
                return jnp.minimum(t, jnp.maximum(self.t[0], t - self.rate[0] * amount))
            return segment(state)[0]
        return jax.lax.while_loop(lambda s: jnp.any((s[1] > 0.) & (s[0] > knots[0])), segment, tuple(state))[0]


def cooling_flow(rin, rout, vc, mdot, cooling):
    """Hot subsonic steady inflow, before wind injection and conduction."""
    t0 = 2. * vc**2 / 3.
    if mdot <= 0 or vc <= 0 or cooling is None or cooling(t0) <= 0:
        raise ValueError("A cooling inflow needs positive mdot, vc and cooling at 2 vc^2/3")
    density_scale = np.sqrt(mdot * vc**2 / (4 * np.pi * cooling(t0)))

    def slopes(x, y):
        u, t = np.exp(y)
        rho = mdot / (4 * np.pi * np.exp(2*x) * u)
        q = (GAMMA - 1) * np.exp(x) * rho * cooling(t) / (u * t)
        d = (2*u**2 - vc**2 - q*t) / (GAMMA*t - u**2)
        return np.array([-2. - d, q + (GAMMA - 1)*d])

    def boundary(inner, outer):
        return np.array([slopes(np.log(rin), inner)[1], outer[1] - np.log(t0)])

    radius = np.geomspace(rin, rout, 128)
    speed = mdot / (4 * np.pi * density_scale * np.sqrt(radius))
    guess = np.log([speed, np.full_like(speed, t0)])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        sol = solve_bvp(slopes, boundary, np.log(radius), guess, tol=1.e-7, max_nodes=4000)
    u, t = np.exp(sol.y)
    if not sol.success or not np.all((u**2 < GAMMA*t) & (t > cooling.t[0])):
        raise ValueError("No hot subsonic solution found. Check inflow rate, cooling law and inner radius")

    def profile(r):
        speed, temp = np.exp(sol.sol(np.log(r)))
        rho = mdot / (4 * np.pi * r**2 * speed)
        return np.stack((rho, -speed, rho*temp), axis=-1)

    return profile, density_scale


class Transport(NamedTuple):
    conductivity: float | Callable = 0.
    diffusivity: float = 0.
    spitzer: float = 0.
    saturation: float = 0.

    def background(self, t, rho, v, r):
        k = self.conductivity(t, v, r) if callable(self.conductivity) else self.conductivity
        if not self.diffusivity:
            return k
        return jnp.where(k >= 0, k + GAMMA/(GAMMA-1)*rho*self.diffusivity, jnp.nan)

    def limit(self, rho, t):
        return 5*self.saturation*rho*t**1.5


def conductance(t, rho, velocity, edges, centers, transport):
    """Face powers per temperature difference. Only the Spitzer channel saturates."""
    r = edges[1:-1]
    area = 4*jnp.pi*r**2
    k = transport.background(t, rho, velocity, centers)
    k = jnp.broadcast_to(jnp.asarray(k, dtype=t.dtype), t.shape)
    safe = jnp.where(k > 0., k, 1.)
    resistance = (r-centers[:-1])/safe[:-1] + (centers[1:]-r)/safe[1:]
    link = jnp.where((k[:-1] > 0) & (k[1:] > 0), area/resistance, 0.)
    link = jnp.where(jnp.all(jnp.isfinite(k) & (k >= 0)), link, jnp.nan)
    if not transport.spitzer:
        return link, 0., 0.

    # Integrate kappa(T) dT across a steep front, including the equal-T limit.
    jump = jnp.diff(t)
    mean = .5*(t[1:]+t[:-1])
    flat = abs(jump) < 1.e-6*mean
    slope = jnp.diff(t**3.5)/(3.5*jnp.where(flat, 1., jump))
    slope = jnp.where(flat, mean**2.5, slope)
    sp = area*transport.spitzer*slope/jnp.diff(centers)
    cap = 0.
    if transport.saturation:
        # The hotter cell supplies the heat carriers.
        sat = transport.limit(rho, t)
        cap = area*jnp.where(jump > 0, sat[1:], sat[:-1])
        sp /= 1 + sp*abs(jump)/cap
    return link+sp, sp, cap


def conduct(t, rho, velocity, mass, edges, centers, dt, transport):
    """SDIRK2 heat transport with insulated boundaries and midpoint conductivity."""
    cv = mass/(GAMMA-1)

    def links(temp):
        return conductance(temp, rho, velocity, edges, centers, transport)

    def solve(temp, link):
        left, right = jnp.pad(link, (1, 0)), jnp.pad(link, (0, 1))
        return jax.lax.linalg.tridiagonal_solve(-left, cv+left+right, -right, (cv*temp)[:, None])[:, 0]

    mid = t
    if transport.spitzer or callable(transport.conductivity):
        mid = solve(t, .5*dt*links(t)[0])
    a = 1 - np.sqrt(.5)
    total, sp, cap = links(mid)
    link = a*dt*total
    first = solve(t, link)
    final = solve(t + ((1-a)/a)*(first-t), link)
    if transport.saturation:
        # The SDIRK stage-averaged gradient can exceed the predictor's gradient.
        power = sp*jnp.diff((1-a)*first + a*final)
        excess = power-jnp.clip(power, -cap, cap)
        final -= dt*jnp.diff(jnp.pad(excess, (1, 1)))/cv
    return final
