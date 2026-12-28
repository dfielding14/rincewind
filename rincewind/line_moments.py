"""How do unresolved fluctuations bias optically thin line measurements?

Use consistent units for all temperatures. Assumes uniform composition and a
loss or photon coefficient proportional to density squared times a function
of temperature. The wind and its charge populations are unchanged.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc, gammaln, hyp1f1, ndtr, roots_legendre


@dataclass(frozen=True)
class Line:
    """Line coefficient per mean density squared, temperature and rms speed."""

    coefficient: np.ndarray
    temperature: np.ndarray
    dispersion: np.ndarray
    coverage: float  # smallest in-table probability of the thermal and speed weights


@dataclass(frozen=True)
class Fluctuations:
    """Volume moments divided by products of volume means.

    For example, clumping = <rho²>/<rho>² and density_pressure =
    <rho p>/(<rho><p>). The optional speed moments use the squared
    fluctuating speed relative to the local bulk flow.
    """

    clumping: float = 1.
    pressure2: float = 1.
    density_pressure: float = 1.
    density_speed2: float = 1.
    pressure_speed2: float = 1.

    @classmethod
    def polytrope(cls, clumping, exponent=5./3.):
        """Lognormal density and pressure proportional to density**exponent."""
        if not np.isfinite([clumping, exponent]).all() or clumping < 1.:
            raise ValueError("Supply a clumping factor of at least one and a finite exponent")
        return cls(clumping, clumping**(exponent**2), clumping**exponent)

    @classmethod
    def from_samples(cls, density, pressure, *, speed2=1., weight=1.):
        """Measure a patch of gas. Use its cell volumes as the usual weight."""
        args = (density, pressure, speed2, weight)
        r, p, v, w = np.broadcast_arrays(*(np.asarray(x, float) for x in args))
        if not all(np.all(np.isfinite(a) & (a >= 0.)) for a in (r, p, v, w)):
            raise ValueError("Use finite, nonnegative samples and weights")
        if w.sum() <= 0.:
            raise ValueError("Supply a nonzero sample weight")
        w = w/w.sum()

        def fluctuation(x):
            mean = np.sum(w*x)
            if mean <= 0.:
                raise ValueError("Density and pressure must have positive means")
            return x/mean - 1.

        r, p = fluctuation(r), fluctuation(p)
        v = fluctuation(v) if np.sum(w*v) > 0. else 0.
        c, q = 1. + np.sum(w*r*r), 1. + np.sum(w*p*p)
        # If the second moment rounds to unity treat that field as uniform.
        r, p = (r if c > 1. else 0.), (p if q > 1. else 0.)
        return cls(c, q, 1. + np.sum(w*r*p), 1. + np.sum(w*r*v), 1. + np.sum(w*p*v))

    def __post_init__(self):
        c, p, z = self.clumping, self.pressure2, self.density_pressure
        a, b = self.density_speed2, self.pressure_speed2
        if not np.isfinite([c, p, z, a, b]).all() or min(c, p) < 1. or min(z, a, b) <= 0.:
            raise ValueError("Require positive mixed moments and second moments of at least one")
        if (z-1.)**2 > (c-1.)*(p-1.) + 4.e-15*c*p:
            raise ValueError("Density and pressure covariance exceeds the product of their widths")
        if (c == 1. and abs(a-1.) > 1.e-12) or (p == 1. and abs(b-1.) > 1.e-12):
            raise ValueError("A uniform field cannot correlate with speed")
        if c == p == z and abs(a-b) > 1.e-12 * max(a, b):
            raise ValueError("At constant temperature the two speed factors must agree")

    def _distribution(self, temperature):
        """Emission-measure mean temperature and variance of its logarithm."""
        c, p, z = self.clumping, self.pressure2, self.density_pressure
        return temperature * (z/c), max(0., np.log(c) + np.log(p) - 2.*np.log(z))

    def line(self, grid, response, *, temperature, dispersion=0., speed_weighted=None,
             speed_limit=None):
        """Fold a table through a lognormal distribution of temperatures.

        'temperature' and 'dispersion' are the mass-weighted mean and
        one-component rms random speed. Tabulate coefficients along the
        first axis of 'response'. Interpolate linearly in log temperature
        and count zero light outside the table. For more accurate widths,
        pass density and pressure moments measured with squared speed as
        the additional weight. Given an upper limit on that component
        of speed, fit the light as a sum of two positive distributions
        so every inferred rms is at most speed_limit. See docs/line-moments.md.
        """
        grid, response = _check_table(grid, response, temperature, dispersion)
        x = np.log(grid)
        if np.any(np.diff(x) <= 0.):
            raise ValueError("The logarithms of the temperature grid must be distinct")
        if speed_limit is not None and (not np.isfinite(speed_limit) or speed_limit < dispersion):
            raise ValueError("The speed limit must be finite and at least the rms speed")

        a, b = self.density_speed2, self.pressure_speed2
        motion = self if speed_weighted is None else speed_weighted
        mean, variance = self._distribution(temperature)
        fast, spread = motion._distribution(temperature * (b/a)) if dispersion else (mean, variance)
        speed, hot = _thermal_weights(x, fast, spread)
        if speed_limit is None or dispersion == 0.:
            w, heat = _thermal_weights(x, mean, variance)
        else:
            fraction, slow, spread = self._complement(motion, dispersion/speed_limit)
            slow *= temperature
            w, heat = _thermal_weights(x, slow, spread)
            w = fraction*speed + (1.-fraction)*w
            heat = fraction*fast/mean*hot + (1.-fraction)*slow/mean*heat
        weights = np.array([w, heat, speed])
        light, thermal, kinetic = np.tensordot(weights, response, (1, 0))
        divisor = np.where(light > 0., light, np.nan)
        scale = a * motion.clumping / self.clumping
        if speed_limit is None or dispersion == 0.:
            width = dispersion * np.sqrt(scale * (kinetic/divisor))
        else:
            width = speed_limit * np.sqrt(np.minimum(fraction*kinetic/divisor, 1.))
        return Line(self.clumping*light, mean * (thermal/divisor),
                    width, weights.sum(axis=1).min())

    def _matrix(self):
        """Volume mean of the outer product of (1, rho/<rho>, P/<P>)."""
        z = self.density_pressure
        return np.array([[1., 1., 1.], [1., self.clumping, z], [1., z, self.pressure2]])

    def _complement(self, motion, ratio):
        """Remove the fraction v²/v_limit² of the light, preserving T and T²."""
        a, b = self.density_speed2, self.pressure_speed2
        total = self._matrix()
        # The volume-weighted mean of v² is its mass-weighted mean divided by a.
        scale = ratio/np.sqrt(a) * np.array([1., a, b])
        fast = np.outer(scale, scale)*motion._matrix()
        rest = total - fast
        norm = np.sqrt(np.diag(total))
        check = rest/np.outer(norm, norm)
        if check.min() < -1.e-13 or np.linalg.eigvalsh(check).min() < -1.e-13:
            raise ValueError("The speed limit is too low for these measured moments")
        if abs(check[1:, 1:]).max() < 1.e-14:
            return 1., 1., 0.  # No remaining emission measure.
        if ratio == 1. or np.min(rest[0]) <= 0.:
            raise ValueError("The remaining light requires finite gas volume, mass and pressure")
        r, p, z = rest[1, 1], rest[2, 2], rest[1, 2]
        if min(r, p, z) <= 0.:
            raise ValueError("The remaining gas must have positive temperature moments")
        variance = np.log(r) + np.log(p) - 2.*np.log(z)
        return fast[1, 1]/self.clumping, z/r, variance if variance > 1.e-14 else 0.


def _thermal_weights(x, mean, variance):
    # Weighting a Gaussian by exp(x) translates its center by its variance.
    center = np.log(mean) - variance/2.
    return (_weights(x, center, np.sqrt(variance)),
            _weights(x, center + variance, np.sqrt(variance)))


def _weights(x, center, scatter):
    """Integral of each linear interpolation basis against a Gaussian."""
    w = np.zeros_like(x)
    if scatter == 0.:
        if x[0] <= center <= x[-1]:
            i = max(np.searchsorted(x, center), 1)
            w[i] = (center - x[i-1]) / (x[i] - x[i-1])
            w[i-1] = 1. - w[i]
        return w

    z = (x - center) / scatter
    # Subtract probabilities in the nearer tail to retain faint emission.
    left, right = z[:-1], z[1:]
    area = np.where(left > 0., ndtr(-left) - ndtr(-right), ndtr(right) - ndtr(left))
    density = np.exp(-.5*z*z) / np.sqrt(2.*np.pi)
    slope = (-np.diff(density) - left*area) * scatter / np.diff(x)
    fraction = np.clip(slope, 0., area)
    w[:-1] += area - fraction
    w[1:] += fraction
    return w


def _check_table(grid, response, temperature, dispersion):
    grid, response = np.asarray(grid, float), np.asarray(response, float)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid) & (grid > 0.)):
        raise ValueError("Supply a finite positive temperature grid")
    if np.any(np.diff(grid) <= 0.) or response.shape[:1] != grid.shape:
        raise ValueError("Match the first response axis to an increasing grid")
    if not np.all(np.isfinite(response) & (response >= 0.)):
        raise ValueError("Line coefficients must be finite and nonnegative")
    if not np.isfinite([temperature, dispersion]).all() or temperature <= 0. or dispersion < 0.:
        raise ValueError("Supply a positive temperature and nonnegative dispersion")
    return grid, response


_GAMMA = 5./3.
_NODES, _WEIGHTS = roots_legendre(24)


@dataclass(frozen=True)
class Compression:
    """Estimate light from adiabatic compressions in monatomic gas.

    recoverable is the fraction of *thermal* energy that can be returned
    to motions by adiabatic expansion to uniform pressure at fixed volume.
    longitudinal is the fraction of *kinetic* energy in compressive modes.
    Density has a gamma distribution. See docs/line-moments.md.
    """

    recoverable: float
    longitudinal: float = 0.

    def __post_init__(self):
        if not (0. <= self.recoverable < 1. and 0. <= self.longitudinal <= 1.):
            raise ValueError("Require recoverable in [0, 1) and longitudinal in [0, 1]")

    @property
    def variance(self):
        """Volume variance of density divided by the squared volume mean."""
        A = -np.log1p(-self.recoverable)
        if A < 1.e-8:
            # Invert the small-variance expansion of the log moment.
            u = 2.*A/(_GAMMA*(_GAMMA-1.))
            return u*(1. + (2.*_GAMMA-1.)*u/6.)

        def residual(x):
            return _log_moment(np.exp(x), _GAMMA) - A

        return np.exp(brentq(residual, -32., 64., xtol=1.e-14))

    def line(self, grid, response, *, temperature, dispersion=0.):
        """Fold an optically thin line table through the density distribution.

        Temperature and dispersion are mass weighted. Dispersion is the
        rms random speed along the line of sight. Interpolate coefficients
        linearly in temperature, counting zero light outside the grid.
        Weak compression uses quadrature in log density to resolve faint lines.
        """
        grid, response = _check_table(grid, response, temperature, dispersion)
        u = self.variance
        g = _GAMMA - 1.
        scale = 1.
        if u == 0.:
            L = T = speed = _weights(grid, temperature, 0.)
        elif u < 1.e-4:
            # Keep the ratios accurate even if the light rounds to a subnormal.
            scale = min(2.**80, np.finfo(float).max/2./max(1., response.max(initial=0.)))
            L, T, speed = _narrow_gamma(grid, temperature, u, scale)
        else:
            # A weight rho**z shifts the shape of the gamma distribution by z.
            L = (1.+u)*_gamma_weights(grid, temperature, u, 2.)
            T = (1.+_GAMMA*u)*_gamma_weights(grid, temperature, u, 2.+g)
            speed = (1.+(1.-g)*u)*_gamma_weights(grid, temperature, u, 2.-g)
        f = self.longitudinal
        K = (1.-f)*L + f*speed
        coverage = min(L.sum()/(1.+u), T.sum()/(1.+_GAMMA*u), K.sum()/(1.+(1.-f*g)*u))
        flux, heat, motion = np.tensordot([L, T, K], response, (1, 0))
        coefficient = flux/scale
        divisor = np.where(coefficient > 0., flux, np.nan)
        return Line(coefficient, temperature*(heat/divisor),
                    dispersion*np.sqrt(motion/divisor), min(1., coverage/scale))


def _log_moment(variance, z):
    """Log of the order-z moment of unit-mean gamma density."""
    u = variance
    if u < 1.e-3:
        # The asymptotic gamma ratio avoids subtracting two large numbers.
        return z*(z-1.)*u*(.5 + u/12.*(1.-2.*z + u*z*(z-1.)))
    shape = 1./u
    return gammaln(shape+z) - gammaln(shape) + z*np.log(u)


def _narrow_gamma(grid, temperature, u, scale):
    """Fold light, heat and longitudinal speed together for a concentrated density."""
    # At large shape, gamma tail probabilities and differences of nearly equal
    # moments lose accuracy. Integrate in x = log(rho/<rho>) / sqrt(u).
    g, sd = _GAMMA-1., np.sqrt(u)
    A = _log_moment(u, _GAMMA)
    offset = grid - temperature
    with np.errstate(divide="ignore", over="ignore"):
        knots = (np.log1p(offset/temperature) + A)/(g*sd)
    # Split at table knots and at unit intervals for Gauss-Legendre quadrature.
    # Beyond |x| = 45 all three densities underflow for u < 1e-4.
    cuts = np.union1d(np.arange(-45., 46.), knots[abs(knots) < 45.])
    cuts = cuts[(cuts >= knots[0]) & (cuts <= knots[-1])]
    i = np.searchsorted(knots, cuts[:-1], side="right") - 1
    half = np.diff(cuts)[:, None]/2.
    x = cuts[:-1, None] + half*(1. + _NODES)
    y = sd*x
    # hyp1f1(1,3,y) = 2 (exp(y)-1-y)/y², well conditioned at zero.
    # The last two terms are Stirling's correction for the normalization.
    exponent = 2.*y - .5*x*x*hyp1f1(1., 3., y) - u/12. + u**3/360.
    density = (np.sqrt(scale)*np.exp(exponent/2.))**2 / np.sqrt(2.*np.pi)
    light = half*_WEIGHTS*density
    change = np.expm1(g*y - A)
    values = np.array([light, light*(1.+change), light*np.exp(-g*y - _log_moment(u, 1.-g))])
    # Evaluate both basis functions directly to retain faint ramps at a knot.
    delta = temperature*change
    span = np.diff(grid)[i, None]
    weights = np.zeros((grid.size, 3))
    for j, distance in ((i, offset[i+1, None]-delta), (i+1, delta-offset[i, None])):
        basis = np.clip(distance/span, 0., 1.)
        np.add.at(weights, j, (values*basis).sum(axis=2).T)
    return weights.T


def _gamma_weights(grid, temperature, variance, z):
    """Linear interpolation weights for the normalized order-z distribution."""
    g = _GAMMA - 1.
    shape = 1./variance
    A = _log_moment(variance, _GAMMA)
    y = shape*((grid/temperature)*np.exp(A))**(1./g)

    def mass(power):
        # Subtract probabilities in the nearer tail for faint lines.
        cdf = gammainc(shape+power, y)
        tail = gammaincc(shape+power, y)
        return np.where(cdf[:-1] > .5, -np.diff(tail), np.diff(cdf))

    area = mass(z)
    log_mean = _log_moment(variance, z+g) - _log_moment(variance, z) - A
    first = (temperature*np.exp(log_mean))*mass(z+g)
    right = np.clip((first - grid[:-1]*area)/np.diff(grid), 0., area)
    w = np.zeros_like(grid)
    w[:-1] = area - right
    w[1:] += right
    return w
