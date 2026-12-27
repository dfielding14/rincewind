"""Spherical atmosphere and thermal sources. T = P/rho in code units."""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

GAMMA = 5. / 3.
COLD = 1.5  # Parcel and shell threshold in units of the cooling cutoff.


def potential(r, vc, rt):
    """Truncated singular isothermal sphere, Phi(infinity) = 0. Require r > 0."""
    if isinstance(vc, (float, int)) and vc == 0.:
        return jnp.zeros_like(r, dtype=float)
    return vc**2 * (jnp.log(jnp.minimum(r / rt, 1.)) - rt / jnp.maximum(r, rt))


class Cooling:
    """Positive log-linear table. Cut off at the first T and extend the last slope."""

    def __init__(self, temperature, rate):
        T, f = np.asarray(temperature, float), np.asarray(rate, float)
        if (T.ndim != 1 or T.shape != f.shape or len(T) < 2 or not np.all(np.diff(T) > 0)
                or not np.all((T > 0) & (f > 0) & np.isfinite(T) & np.isfinite(f))):
            raise ValueError("Need increasing positive temperatures and positive finite cooling rates")
        self.T, self.rate = T, f
        self.slope = np.diff(np.log(f)) / np.diff(np.log(T))

    @property
    def cutoff(self):
        return self.T[0]

    @classmethod
    def power_law(cls, amplitude, exponent, cutoff):
        T = np.array([cutoff, 2. * cutoff], dtype=float)
        return cls(T, amplitude * T**float(exponent))

    def __call__(self, temperature):
        """Lambda for the steady-state calculation."""
        return np.where(temperature > self.cutoff, self.rate_at(temperature, np), 0.)

    def rate_at(self, temperature, xp=jnp):
        """Positive cooling-side rate for mesh length estimates."""
        knots, rates, slopes = map(xp.asarray, (self.T, self.rate, self.slope))
        i = xp.clip(xp.searchsorted(knots, temperature)-1, 0, len(slopes)-1)
        return rates[i]*(xp.maximum(temperature, self.cutoff)/knots[i])**slopes[i]

    def cooled(self, temperature, rho, dt):
        """Integrate dT/dt = -(gamma-1) rho Lambda(T) exactly across table breaks."""
        knots, rates, slopes = map(jnp.asarray, (self.T[:-1], self.rate[:-1], self.slope))

        def segment(state):
            T, remaining = state
            i = jnp.maximum(jnp.searchsorted(knots, T, side="left") - 1, 0)
            low, a = knots[i], 1. - slopes[i]
            # Work downward from T to avoid subtracting nearly equal cooling times.
            y = jnp.log(jnp.maximum(T / low, 1.))
            tau = low / rates[i] * jnp.exp(a * y)
            crossing = tau * jnp.where(a == 0., y, -jnp.expm1(-a * y) / a)
            fraction = jnp.minimum(remaining, crossing) / tau
            change = jnp.where(a == 0., -fraction, jnp.log1p(-a * fraction) / a)
            new = jnp.where(remaining >= crossing, low, T * jnp.exp(change))
            return jnp.minimum(T, new), jnp.maximum(0., remaining - crossing)

        state = jnp.broadcast_arrays(jnp.asarray(temperature, float), (GAMMA - 1) * rho * dt)
        if len(self.slope) == 1:
            if self.slope[0] == 0.:
                T, amount = state
                return jnp.minimum(T, jnp.maximum(self.cutoff, T - self.rate[0] * amount))
            return segment(state)[0]
        return jax.lax.while_loop(lambda s: jnp.any((s[1] > 0.) & (s[0] > self.cutoff)), segment, tuple(state))[0]


class Transport(NamedTuple):
    conductivity: float | Callable = 0.
    diffusivity: float = 0.
    spitzer: float = 0.
    saturation: float = 0.

    def background(self, T, rho, v, r, xp=jnp):
        k = self.conductivity(T, v, r) if callable(self.conductivity) else self.conductivity
        if not self.diffusivity:
            return k
        # El-Badry et al. use kappa_mix = rho R D. Here T = P/rho, so R = 1.
        return xp.where(k >= 0, k + rho*self.diffusivity, xp.nan)

    def limit(self, rho, T):
        return 5*self.saturation*rho*T**1.5


def conductance(T, rho, velocity, edges, centers, transport, *, geometry=None):
    """Face powers per temperature difference. Only the Spitzer channel saturates."""
    r = edges[1:-1]
    area = 4*jnp.pi*r**2 if geometry is None else geometry.area(r, jnp)
    k = transport.background(T, rho, velocity, centers)
    k = jnp.broadcast_to(jnp.asarray(k, dtype=T.dtype), T.shape)
    safe = jnp.where(k > 0., k, 1.)
    resistance = (r-centers[:-1])/safe[:-1] + (centers[1:]-r)/safe[1:]
    link = jnp.where((k[:-1] > 0) & (k[1:] > 0), area/resistance, 0.)
    link = jnp.where(jnp.all(jnp.isfinite(k) & (k >= 0)), link, jnp.nan)
    if not transport.spitzer:
        return link, 0., 0.

    # Integrate kappa(T) dT across a steep front, including the equal-T limit.
    jump = jnp.diff(T)
    mean = .5*(T[1:]+T[:-1])
    flat = abs(jump) < 1.e-6*mean
    slope = jnp.diff(T**3.5)/(3.5*jnp.where(flat, 1., jump))
    slope = jnp.where(flat, mean**2.5, slope)
    sp = area*transport.spitzer*slope/jnp.diff(centers)
    cap = 0.
    if transport.saturation:
        # The hotter cell supplies the heat carriers.
        sat = transport.limit(rho, T)
        cap = area*jnp.where(jump > 0, sat[1:], sat[:-1])
        sp /= 1 + sp*abs(jump)/cap
    return link+sp, sp, cap


def conduct(T, rho, velocity, mass, edges, centers, dt, transport, *, probes=None, geometry=None):
    """SDIRK2 with insulated ends. Optional face probes return integrated outward heat."""
    cv = mass/(GAMMA-1)

    def links(T):
        return conductance(T, rho, velocity, edges, centers, transport, geometry=geometry)

    def solve(T, link):
        left, right = jnp.pad(link, (1, 0)), jnp.pad(link, (0, 1))
        return jax.lax.linalg.tridiagonal_solve(-left, cv+left+right, -right, (cv*T)[:, None])[:, 0]

    mid = T
    if transport.spitzer or callable(transport.conductivity):
        mid = solve(T, .5*dt*links(T)[0])
    a = 1 - np.sqrt(.5)
    total, sp, cap = links(mid)
    link = a*dt*total
    first = solve(T, link)
    final = solve(T + ((1-a)/a)*(first-T), link)
    if probes is not None:
        # Face i separates cells i-1 and i. Use both implicit stages before
        # applying the saturation correction, which removes a face power.
        i = jnp.clip(probes-1, 0, len(T)-2)
        jump = (1-a)*(first[i+1]-first[i]) + a*(final[i+1]-final[i])
        outward = -total[i]*jump
    if transport.saturation:
        # The SDIRK stage-averaged gradient can exceed the predictor's gradient.
        power = sp*jnp.diff((1-a)*first + a*final)
        excess = power-jnp.clip(power, -cap, cap)
        final -= dt*jnp.diff(jnp.pad(excess, (1, 1)))/cv
        if probes is not None:
            outward += excess[i]
    if probes is not None:
        return final, jnp.where((probes > 0) & (probes < len(T)), dt*outward, 0.)
    return final
