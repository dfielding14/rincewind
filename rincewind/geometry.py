"""Stationary flow tubes from Nguyen & Thompson (2021), equations 23–26."""

from dataclasses import asdict, dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np


SPHERE = 4*np.pi
# On intervals of at most one sigmoid width, Gaussian quadrature
# resolves all three moments to double precision.
_nodes, _weights = np.polynomial.legendre.leggauss(9)
_nodes, _weights = (_nodes+1)/2, _weights/2


def _check(R, omega, *lengths):
    if not all(0 < x < np.inf for x in (R, omega, *lengths)) or omega > SPHERE:
        raise ValueError("Use positive finite tube radii, scales and a solid angle at most 4 pi")


def _spherical(a, b):
    """Integrals of r², r³ and r. Factor out the width of thin cells."""
    dr = b-a
    return dr*(a*a+a*b+b*b)/3, dr*(a+b)*(a*a+b*b)/4, dr*(a+b)/2


class _Tube:
    def mean_area(self, a, b, xp=np):
        """Area averaged along a moving face, including the stationary limit."""
        lo, hi = xp.minimum(a, b), xp.maximum(a, b)
        volume = self.moments(lo, hi, xp)[0]
        return xp.where(hi == lo, self.area(lo, xp), volume/xp.where(hi == lo, 1., hi-lo))

    def radius(self, a, b, f):
        """Invert the volume fraction in a cell for ambient mass tracers."""
        a, b, f = jnp.broadcast_arrays(*(jnp.asarray(v, dtype=float) for v in (a, b, f)))
        f = jnp.clip(f, 0., 1.)
        target = self.moments(a, b, jnp)[0]*f

        # Newton iterations converge quickly in well-resolved cells.
        # Safeguard the bracket and fall back to bisection across a throat.
        def update(state):
            i, left, right, r, _ = state
            error = self.moments(a, r, jnp)[0]-target
            left = jnp.where(error < 0, r, left)
            right = jnp.where(error > 0, r, right)
            trial = r-error/self.area(r, jnp)
            use = (i < 8) & (left < trial) & (trial < right)
            new = jnp.where(use, trial, .5*(left+right))
            done = abs(trial-r) <= 2*jnp.finfo(r.dtype).eps*r
            new = jnp.where(done, r, new)
            return i+1, left, right, new, jnp.any(new != r)

        initial = (0, a, b, jnp.where(f == 1., b, a+f*(b-a)), True)
        return jax.lax.while_loop(lambda s: (s[0] < 60) & s[4], update, initial)[3]


@dataclass(frozen=True)
class Flared(_Tube):
    """A flared cylinder joined continuously to omega*r² at the source R."""

    R: float
    scale: float
    omega: float = SPHERE

    def __post_init__(self):
        _check(self.R, self.omega, self.scale)

    @property
    def coefficient(self):
        return self.omega*(self.R/np.hypot(self.scale, self.R))**2

    def area(self, r, xp=np):
        r = xp.asarray(r)
        return xp.where(r <= self.R, self.omega*r*r, self.coefficient*(self.scale**2+r*r))

    def dlog_area(self, r, xp=np):
        r = xp.asarray(r)
        return xp.where(r <= self.R, 2., 2*r*r/(self.scale**2+r*r))

    def d2log_area(self, r, xp=np):
        h = self.dlog_area(r, xp)
        return h*(2-h)

    def moments(self, a, b, xp=np):
        """Integrals of A, r A, A/r from a to b (0 < a <= b)."""
        r = xp.clip(self.R, a, b)
        inside = _spherical(a, r)
        outside = _spherical(r, b)
        pipe = (b-r, outside[2], xp.log1p((b-r)/r))
        return tuple(self.omega*x + self.coefficient*(y+self.scale**2*z)
                     for x, y, z in zip(inside, outside, pipe))


@dataclass(frozen=True)
class Fluted(_Tube):
    """Kopp–Holzer tube with final/initial solid angle ratio factor."""

    R: float
    factor: float
    center: float
    width: float
    omega: float = SPHERE

    def __post_init__(self):
        _check(self.R, self.omega, self.center, self.width)
        if (self.center < self.R or not 0 < self.factor < np.inf
                or self.omega*self.factor > SPHERE):
            raise ValueError("Require center >= R, factor > 0 and omega*factor <= 4 pi")
        if self.width < 32*np.finfo(float).eps*self.center:
            raise ValueError("Tube width is too small to resolve at this radius")

    def _angle(self, r, xp):
        if self.factor == 1:
            return xp.ones_like(r), xp.zeros_like(r), xp.zeros_like(r)
        # f = 1 + (factor - 1) * (e^z - e^z0)/(1 + e^z).
        # Evaluate as a convex combination even for strong contractions.
        z = (r-self.center)/self.width
        z0 = (self.R-self.center)/self.width
        e = xp.exp(-abs(z))
        s = xp.where(z >= 0, 1., e)/(1+e)
        complement = xp.where(z >= 0, e, 1.)/(1+e)
        initial = (1+np.exp(z0))*complement
        final = -s*xp.expm1(xp.minimum((self.R-r)/self.width, 0.))
        f = xp.where(r <= self.R, 1., initial+self.factor*final)
        df = xp.where(r <= self.R, 0., (self.factor-1)*initial*s)
        return f, df, df*(complement-s)

    def area(self, r, xp=np):
        r = xp.asarray(r)
        return self.omega*r*r*self._angle(r, xp)[0]

    def dlog_area(self, r, xp=np):
        r = xp.asarray(r)
        f, df, _ = self._angle(r, xp)
        return 2+(r/self.width)*df/f

    def d2log_area(self, r, xp=np):
        r = xp.asarray(r)
        f, df, ddf = self._angle(r, xp)
        h = (r/self.width)*df/f
        return h-h*h+(r/self.width)**2*ddf/f

    def _integrate(self, a, b, xp):
        a, b = xp.asarray(a), xp.asarray(b)
        r = a[..., None]+(b-a)[..., None]*xp.asarray(_nodes)
        w = self.omega*xp.asarray(_weights)*self._angle(r, xp)[0]*r
        return tuple((b-a)*xp.sum(t, axis=-1) for t in (w*r, w*r*r, w))

    @cached_property
    def _table(self):
        # Coarse predictors and swept faces can span the entire transition.
        # Tabulate whole intervals and integrate partial intervals directly.
        # Outside the table, f differs from a constant by < machine epsilon.
        tail = 40+abs(np.log(self.factor))
        start = max(self.R, self.center-tail*self.width)
        n = int(np.ceil((self.center-start)/self.width+tail))
        knots = start+self.width*np.arange(n+1)
        integrals = self._integrate(knots[:-1], knots[1:], np)
        # Use the smaller cumulative sum to minimize subtraction error.
        left = [np.r_[0., np.cumsum(v, dtype=np.longdouble)].astype(float) for v in integrals]
        right = [np.r_[np.cumsum(v[::-1], dtype=np.longdouble)[::-1], 0.].astype(float) for v in integrals]
        return knots, left, right

    def moments(self, a, b, xp=np):
        """Integrals of A, r A, A/r from a to b (0 < a <= b)."""
        if self.factor == 1:
            return tuple(self.omega*t for t in _spherical(a, b))
        knots, left, right = self._table
        end = len(knots)-1
        i = xp.clip(xp.ceil((a-knots[0])/self.width), 0, end).astype(int)
        j = xp.clip(xp.floor((b-knots[0])/self.width), i, end).astype(int)
        c = xp.clip(xp.asarray(knots)[i], a, b)
        d = xp.clip(xp.asarray(knots)[j], a, b)
        first, last = self._integrate(a, c, xp), self._integrate(d, b, xp)
        result = []
        for u, v, l, r in zip(first, last, left, right):
            l, r = xp.asarray(l), xp.asarray(r)
            full = xp.where(l[i] < r[j], l[j]-l[i], r[i]-r[j])
            result.append(u+full+v)
        return tuple(result)


_KINDS = dict(flared=Flared, fluted=Fluted)


def describe(geometry):
    """Plain scalar archive fields. Older archives are spherical."""
    if geometry is None:
        return {}
    return dict(geometry_kind=type(geometry).__name__.lower(),
                **{"geometry_"+k: float(v) for k, v in asdict(geometry).items()})


def from_run(run):
    """Recover a tube from a result dictionary, npz archive or checkpoint settings."""
    if "geometry_kind" not in run:
        return None
    tube = _KINDS[str(run["geometry_kind"])]
    return tube(**{k: float(run["geometry_"+k]) for k in tube.__dataclass_fields__})


def add_options(parser):
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--flared", type=float, metavar="SCALE",
                        help="Flared cylinder with break radius SCALE")
    models.add_argument("--fluted", type=float, nargs=3, metavar=("FACTOR", "CENTER", "WIDTH"),
                        help="Sigmoid change in solid angle by FACTOR, centered at CENTER with scale WIDTH")
    parser.add_argument("--omega", type=float, help="Solid angle at the wind source in steradians (default 4 pi)")


def parse_options(args, rsrc):
    omega = args.pop("omega", SPHERE)
    if "fluted" in args:
        args["geometry"] = Fluted(rsrc, *args.pop("fluted"), omega=omega)
    elif "flared" in args:
        args["geometry"] = Flared(rsrc, args.pop("flared"), omega=omega)
    elif omega != SPHERE:
        args["geometry"] = Fluted(rsrc, 1., rsrc, rsrc, omega=omega)
