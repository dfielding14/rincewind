"""Integrate a steady shear layer in order of increasing wind mass fraction.

x is enthalpy above the cold gas in units of the total available energy.
Y is wind mass fraction, k the fraction of the energy supplied by shear.
For a normalized cooling integral J(x), the first integral of the energy
equation is (dx/dY)² = beta² + eta J(x) - 4 k x. Here beta is the
fraction of the incident power conducted into the cloud. Choose eta so the path
from the cold enthalpy to the hot enthalpy spans exactly one unit of Y.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def integral(x, rate):
    return np.r_[0., np.cumsum(np.diff(x) * (rate[1:] + rate[:-1]) * .5)]


def _extrema(x, rate, origin=0.):
    """Insert extrema of (x-origin)/J(x) where the ratio is positive."""
    if 0. < origin < x[-1] and origin not in x:
        knots = np.sort(np.r_[x, origin])
        x, rate = knots, np.interp(knots, x, rate)
    area = integral(x, rate)
    offset = x - origin
    d = area - offset * rate
    change = (d[1:] < 0.) != (d[:-1] < 0.)
    i = np.flatnonzero(change & (d[1:] != 0.) & (d[:-1] != 0.) & (np.diff(rate) != 0.))
    slope = np.diff(rate)[i] / np.diff(x)[i]
    cross = origin + np.sqrt(offset[i]**2 + 2. * d[i] / slope)
    inside = (cross > x[i]) & (cross < x[i+1])
    cross, i = cross[inside], i[inside]
    # At the extremum the local rate equals its mean up to that point.
    # Use this identity when the rate rises steeply just above a knot.
    q = (2. * area[i] + (cross-x[i]) * rate[i]) / (cross-origin + offset[i])
    knots = np.r_[x, cross]
    order = np.argsort(knots)
    return knots[order], np.r_[rate, q][order]


def _lengths(x, speed, curvature):
    """Integrate dx/|x'| on each bin, where x''' = curvature * x'."""
    freq = np.sqrt(abs(curvature))
    with np.errstate(divide="ignore", invalid="ignore"):
        half = np.diff(x) / (speed[1:] + speed[:-1])
        z = half * freq
        length = 2. * half
        positive = (curvature > 0.) & (z > 1.e-7)
        negative = (curvature < 0.) & (z > 1.e-7)
        length[positive] = 2. * np.arctanh(np.minimum(z[positive], 1.)) / freq[positive]
        length[negative] = 2. * np.arctan(z[negative]) / freq[negative]
    return length


def _log(x):
    return np.log(x) if x > 0. else -np.inf


class Curve:
    """Cooling rate per volume multiplied by the assumed transport law."""

    def __init__(self, x, rate, shear, hot, to_cloud=0.):
        self.k = shear
        base = to_cloud**2
        self.origin = min(x[-1], base/(4.*shear)) if shear else 0.
        self.x, rate = _extrema(x, rate, self.origin)
        self.hot = np.searchsorted(self.x, hot)
        area = integral(self.x, rate)
        self.normal = area[self.hot]
        if self.normal <= 0.:
            raise ValueError("Supply positive integrated losses between cloud and wind")
        self.area = area / self.normal
        self.rate = rate / self.normal
        self.slope = np.diff(self.rate) / np.diff(self.x)

        # The squared derivative has to stay positive up to the wind enthalpy.
        self.excess = np.maximum(base - 4.*shear*self.x, 0.)
        if base == 0.:
            self.threshold = 4. * shear * np.r_[1. / self.rate[0], self.x[1:] / self.area[1:]]
        else:
            if shear and np.any((self.x >= self.origin) & (self.area == 0.)):
                raise ValueError("The surface heat flux cannot cross the gap in cooling")
            required = np.maximum(4.*shear*self.x - base, 0.)
            self.threshold = required / np.where(self.area > 0., self.area, 1.)
        self.barrier = np.argmax(self.threshold[:self.hot+1])
        self.lower = self.threshold[self.barrier]
        self.balance = np.isclose(self.threshold * self.rate, 4.*shear, rtol=1.e-12, atol=0.)

    def _delay(self, a, gap, x, speed, curvature, length):
        """Resolve a logarithmically long passage near loss balance.

        At a smooth barrier a, J(a) = (a-origin) J'(a) and eta_min J'(a) = 4k.
        Thus |x'(a)|² = exp(gap) J(a). Substituting this into the atanh
        avoids subtracting two nearly equal speeds, even as exp(gap) -> 0.
        """
        if not self.balance[a] or self.excess[a] > 0.:
            return
        for n in (a - 1, a + 1):
            if not 0 <= n < len(x):
                continue
            i = min(n, a)
            if curvature[i] <= 0.:
                continue
            freq = np.sqrt(curvature[i])
            b = freq * abs(x[n] - x[a])
            if b < .7 * (speed[n] + speed[a]):
                continue
            numerator = _log(speed[a] + speed[n] + b)
            offset = self.rate[a]*(x[n]-self.origin)
            denominator = np.logaddexp(.5 * (gap + _log(self.area[a])),
                                       gap + _log(offset / (speed[n] + b)))
            length[i] = (numerator - denominator) / freq

    def _turn(self, end, gap, x, power, square, curvature):
        """Find the first zero of the quadratic squared speed within the last bin."""
        n = len(x) - 1
        c = curvature[-1]
        q = self.rate[n]
        width = x[-1] - x[-2]

        # If the turn approaches a cooling minimum the slope at the zero
        # vanishes. Retain its logarithm to integrate through this last bin.
        if n == end and c > 0. and self.balance[n]:
            grad = .5 * (gap + _log(np.exp(gap)*q*q + 4.*c*self.area[n]))
            ratio = np.exp(gap - grad)
            offset = 2. * self.area[n] * ratio / (1. + q*ratio)
            if offset < .5 * width:
                x[-1] -= offset
                power[-1] -= c * offset
                arg = _log(c * (width-offset)) - grad
                value = arg + np.log(4.) if arg > 40. else 2.*np.arcsinh(np.exp(.5*arg))
                return value / np.sqrt(c)
        if square[n] < 0.:
            b = 2. * power[-2] - 4. * self.k
            discr = np.sqrt(max(0., b*b - 4.*c*square[n-1]))
            distance = (2. * square[n-1] / (discr - b) if b <= 0.
                        else -(discr + b) / (2. * c))
            x[-1] = x[-2] + distance
            power[-1] = power[-2] + c * distance
            if 0. < distance < 1.e-5 * x[-2]:
                # Near the onset of a reversal x_turn can round to x_hot.
                # Its interval in Y can still be as large as sqrt(eps).
                v = np.array([np.sqrt(square[n-1]), 0.])
                return _lengths(np.array([0., distance]), v, curvature[-1:])[0]
        return None

    def _path(self, coordinate, start, end=None):
        """Return the exact trajectory for a trial rate in a specified interval."""
        threshold = self.threshold
        lo = threshold[start]
        gap = coordinate
        if end is not None:
            # Log odds retain the distance to either critical rate, even
            # for a solution indistinguishable from that rate in float64.
            hi = threshold[end]
            span = _log(hi-lo)
            gap = span - np.logaddexp(0., -coordinate)
            remaining = span - np.logaddexp(0., coordinate)
        eta = lo + np.exp(gap)
        diff = (lo - threshold) + np.exp(gap)
        if end is not None and coordinate > 0.:
            diff = (hi - threshold) - np.exp(remaining)
        square = diff * self.area + self.excess
        n = self.hot
        if end is not None:
            n = max(n, start + 1)
            turn = np.flatnonzero(square[n:end+1] <= 0.)
            n = n + turn[0] if turn.size else end

        x = self.x[:n+1].copy()
        power = .5 * eta * self.rate[:n+1]
        curvature = .5 * eta * self.slope[:n]
        last = None
        if end is not None:
            last = self._turn(end, remaining, x, power, square, curvature)
            if x[-1] == x[-2] and last is None:
                n -= 1
                x, power, curvature = x[:-1], power[:-1], curvature[:-1]
            square[n] = 0.

        speed = np.sqrt(np.maximum(0., square[:n+1]))
        length = _lengths(x, speed, curvature)
        self._delay(start, gap, x, speed, curvature, length)
        if last is not None:
            length[-1] = last
        if end is not None:
            # Traverse the part above the hot enthalpy in both directions.
            back = slice(self.hot, -1)
            x = np.r_[x, x[back][::-1]]
            power = np.r_[power, power[back][::-1]]
            speed = np.r_[speed, speed[back][::-1]]
            length = np.r_[length, length[self.hot:][::-1]]
        return eta, x, power, speed, length

    def paths(self):
        """Find a rising solution and seek paths with one temperature reversal."""
        def error(t):
            return self._path(t, start, end)[-1].sum() - 1.

        def root(a, b):
            t = brentq(error, a, b, xtol=1.e-13, rtol=1.e-13)
            return self._path(t, start, end)

        def near_start():
            t = -96.
            # At a regular wind endpoint the limiting duration is finite.
            # When heating balances cooling there, it can still diverge.
            if not self.excess[start] and (start != self.hot or self.balance[start]):
                while t > -1.e15 and error(t) < 0.:
                    t *= 2.
            return t

        start, end = self.barrier, None
        low = near_start()
        if error(low) >= 0.:
            high = _log(max(1., self.lower))
            while error(high) > 0.:
                high += 3.
            profile = root(low, high)
            yield profile
            # A turning solution must reach the wind enthalpy in less
            # than one unit of Y, so its eta must exceed the rising eta.
            if profile[0] >= self.threshold[self.hot:].max():
                return
        if self.k <= .5:
            return

        # A new maximum of the threshold separates possible turns. At an
        # interior maximum the passage time diverges on *both* sides.
        peaks = np.flatnonzero(np.diff(np.signbit(np.diff(self.threshold)))) + 1
        for end in np.r_[peaks[peaks > self.hot], len(self.x)-1]:
            if self.threshold[end] <= self.threshold[start] * (1. + 1.e-14):
                continue
            low, high = near_start(), 96.
            while end < len(self.x)-1 and error(high) < 0. and high < 1.e15:
                high *= 2.
            # Even a single rising interval of the threshold can admit
            # several durations. Test turns at the actual cooling knots.
            a, b = self.threshold[start], self.threshold[end]
            knots = self.threshold[max(self.hot, start+1):end]
            knots = knots[(knots > a) & (knots < b)]
            odds = np.log(knots-a) - np.log(b-knots)
            grid = np.unique(np.r_[low, -20., -12., np.arange(-8., 8.5, .5),
                                   12., 20., high, odds])
            for a, b in _crossings(grid, error):
                yield root(a, b)
            start = end


def _crossings(grid, error):
    """Seek close pairs of rates near local extrema in the duration."""
    value = [error(t) for t in grid]
    samples = list(zip(grid, value))
    for i in range(1, len(grid) - 1):
        sign = np.sign(value[i])
        near = min(sign * value[i-1], sign * value[i+1])
        if abs(value[i]) + 1.e-12 < near:
            bottom = minimize_scalar(lambda t: sign*error(t), method="bounded",
                                     bounds=(grid[i-1], grid[i+1]))
            if bottom.fun < 0.:
                samples.append((bottom.x, sign * bottom.fun))
    samples.sort()
    for (a, v), (b, w) in zip(samples, samples[1:]):
        if (v < 0.) != (w < 0.):
            yield a, b


def _shape(p, z, direction):
    """(cosh(pz)-1)/(cosh(z)-1), or the circular equivalent."""
    result = p**2
    plus = (direction > 0.) & (z > 1.e-6)
    minus = (direction < 0.) & (z > 1.e-6)
    a, b = z[plus], .5 * z[minus]
    result[plus] = np.exp((p[plus]-1.) * a) * (np.expm1(-p[plus]*a) / np.expm1(-a))**2
    result[minus] = (np.sin(p[minus]*b) / np.sin(b))**2
    return result


def sample(x, power, speed, length, refine=0):
    """Quadrature for the exact temperature profile in each linear cooling bin."""
    knots = np.r_[0., np.cumsum(length)]
    if not np.all(length > 0.) or not abs(knots[-1] - 1.) < 1.e-8:
        raise ValueError("Could not resolve the temperature path")
    curvature = np.divide(np.diff(power), np.diff(x), out=np.zeros_like(length),
                          where=np.diff(x) != 0.)
    z = np.sqrt(abs(curvature)) * length
    t, weight = np.polynomial.legendre.leggauss(8)
    t, weight = .5 * (1. + t), .5 * weight

    # Near a cooling minimum the profile can be flat over almost the
    # whole bin. Put additional quadrature nodes near its two edges.
    extra = np.array([])
    if refine:
        ends = np.geomspace(1.e-10, .1, 24*refine+1)
        extra = np.unique(np.r_[ends, 1.-ends, np.linspace(0., 1., 16*refine+1)])
    start = np.searchsorted(extra, knots[:-1], side='right')
    stop = np.searchsorted(extra, knots[1:])
    divide = (z >= 4.) | (stop > start)
    use = np.flatnonzero(~divide)
    ids = [np.repeat(use, t.size)]
    nodes = [np.tile(t, use.size)]
    widths = [(length[use, None] * weight).ravel()]
    for i in np.flatnonzero(divide):
        bounds = np.array([0., 1.])
        if z[i] >= 4.:
            edge = np.arange(2., min(40., .5*z[i]), 2.) / z[i]
            bounds = np.r_[0., edge, .5, 1.-edge[::-1], 1.]
        if stop[i] > start[i]:
            cut = (extra[start[i]:stop[i]]-knots[i])/length[i]
            bounds = np.unique(np.r_[bounds, np.clip(cut, 0., 1.)])
        step = np.diff(bounds)[:, None]
        ids.append(np.full(step.size * t.size, i, dtype=int))
        nodes.append((bounds[:-1, None] + step*t).ravel())
        widths.append((length[i] * step * weight).ravel())

    i, p, dy = map(np.concatenate, (ids, nodes, widths))
    left = 1. - _shape(1.-p, z[i], curvature[i])
    right = _shape(p, z[i], curvature[i])
    total = speed[i] + speed[i+1]
    # With two stationary edges this bin spans half a period and left=right.
    f = np.divide(speed[i]*left + speed[i+1]*right, total, out=right, where=total > 0.)
    energy = (1.-f)*x[i] + f*x[i+1]
    # Interior quadrature nodes can round to an endpoint in a tiny last bin.
    y = np.minimum(knots[i] + length[i]*p, np.nextafter(1., 0.))
    intensity = (1.-f)*power[i] + f*power[i+1]
    order = np.argsort(y)
    return y[order], energy[order], intensity[order], dy[order]
