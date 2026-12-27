"""Stationary flow tubes with analytic or measured cross-sectional areas."""

from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator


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
            trial = r-error/jnp.where(error == 0, 1., self.area(r, jnp))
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


def _cubic(piece, r, offset=0.):
    """Coefficients of the same cubic expanded about r + offset."""
    origin, c0, c1, c2, c3 = piece
    x = (r-origin)+offset
    return (c0+x*(c1+x*(c2+x*c3)), c1+x*(2*c2+3*x*c3), c2+3*x*c3, c3)


def _cubic_moments(a, b, piece, xp):
    """Integrate A, r A and A/r on a single polynomial piece."""
    h = (b-a)/2
    m = a+h
    # With t = (r-m)/h, write A = p + q t + s t² + u t³.
    p, q, s, u = _cubic(piece, a, h)
    q, s, u = q*h, s*h*h, u*h*h*h
    volume = 2*h*(p+s/3)
    first = m*volume + 2*h*h*(q/3+u/5)

    # Divide A(t) by 1+z t and keep the even terms. The remaining
    # integral J = mean[t⁴/(1+z t)] has a removable singularity at z=0.
    z = h/xp.where(m > 0, m, 1.)
    z2 = z*z
    safe = xp.where(z > .25, z, 1.)
    log_ratio = xp.log1p(2*h/xp.where(a > 0, a, 1.))
    exact = (log_ratio/(2*safe)-1-z2/3)/safe**4
    # For z <= 1/4 the first omitted term is below 8e-18.
    series = 0.
    for k in range(12, -1, -1):
        series = 1/(5+2*k) + z2*series
    J = xp.where(z > .25, exact, series)
    d = s-z*q+z2*p
    inverse = 2*z*(p+d/3+(z2*d-z*u)*J)
    # Only the conical core reaches zero, where A/r = omega*r.
    return volume, first, xp.where(a == 0, 2*h*m*piece[3], inverse)


@dataclass(frozen=True)
class Tabulated(_Tube):
    """Positive area samples, joined to a conical source at R.

    Outside R use a shape-preserving cubic (PCHIP) in radius and area.
    By default hold the nearest area fixed outside the sampled range.
    Set cone_start beyond the last sample to join smoothly to a cone with
    that sample's A/r². For axial heights A/r² need not be a solid angle.
    """

    R: float
    radii: tuple[float, ...]
    areas: tuple[float, ...]
    cone_start: float | None = None

    def __post_init__(self):
        r, A = np.asarray(self.radii, dtype=float), np.asarray(self.areas, dtype=float)
        if (r.ndim != 1 or r.size < 2 or A.shape != r.shape or not np.isfinite(r).all()
                or r[0] < 0 or np.any(np.diff(r) <= 0) or not 0 < self.R < r[-1]):
            raise ValueError("Need at least two ordered nonnegative radii, matching areas and 0 < R < last radius")
        if not np.isfinite(A).all() or np.any(A <= 0):
            raise ValueError("Tabulated areas must be positive and finite")
        if self.cone_start is not None:
            if np.ndim(self.cone_start) or not r[-1] < self.cone_start < np.inf:
                raise ValueError("cone_start must be finite and beyond the last sampled radius")
            object.__setattr__(self, "cone_start", float(self.cone_start))
        # Immutable samples give unambiguous equality and hashing for
        # matched controls and the cached cooling-flow solution.
        object.__setattr__(self, "radii", tuple(r.tolist()))
        object.__setattr__(self, "areas", tuple(A.tolist()))

    @cached_property
    def _pieces(self):
        r, A = np.asarray(self.radii), np.asarray(self.areas)
        if self.cone_start is not None:
            # A repeated area sets the PCHIP slope at the last sample to zero.
            r, A = np.r_[r, self.cone_start], np.r_[A, A[-1]]
        # Expand each cubic about its smaller endpoint area. This avoids
        # subtracting large terms near the bottom of a deep contraction.
        forward = PchipInterpolator(r, A).c[::-1]
        backward = PchipInterpolator(-r[::-1], A[::-1]).c[::-1, ::-1]
        backward[1::2] *= -1
        falling = A[1:] < A[:-1]
        origin = np.where(falling, r[1:], r[:-1])
        pieces = np.vstack((origin, np.where(falling, backward, forward)))
        pieces = np.column_stack(([0., A[0], 0., 0., 0.], pieces, [0., A[-1], 0., 0., 0.]))
        if self.cone_start is not None:
            z0, z1 = self.radii[-1], self.cone_start
            A0 = self.areas[-1]
            omega = A0/z0**2
            # Cubic Hermite join from (A0, 0) to (omega*z1², 2*omega*z1).
            h = z1-z0
            d = omega*(z1+z0)
            p = 2*omega*z1
            pieces[:, -2] = [z0, A0, 0., (3*d-p)/h, (p-2*d)/h**2]
            pieces[:, -1] = [0., 0., 0., omega, 0.]

        # Keep samples inside R when fitting the slopes. Replace the
        # interpolated area there by A(R)*(r/R)² for volume injection.
        i = np.searchsorted(r, self.R, side="right")
        omega = _cubic(pieces[:, i], self.R)[0]/self.R**2
        core = [0., 0., 0., omega, 0.]
        return np.r_[self.R, r[i:]], np.column_stack((core, pieces[:, i:]))

    @property
    def knots(self):
        """Joins where the slope or curvature can jump."""
        return self._pieces[0].copy()

    @property
    def omega(self):
        """Area at the source divided by R²."""
        return self._pieces[1][3, 0]

    def _evaluate(self, r, xp):
        knots, pieces = self._pieces
        # Short measurement tables need no binary search inside a JAX loop.
        if xp is np:
            i = np.searchsorted(knots, r, side="right")
        else:
            i = xp.sum(xp.asarray(knots) <= r[..., None], axis=-1)
        return _cubic(xp.asarray(pieces)[:, i], r)

    def area(self, r, xp=np):
        return self._evaluate(xp.asarray(r), xp)[0]

    def dlog_area(self, r, xp=np):
        r = xp.asarray(r)
        A, dA, _, _ = self._evaluate(r, xp)
        return xp.where(r < self.R, 2., r*dA/xp.where(A > 0, A, 1.))

    def d2log_area(self, r, xp=np):
        r = xp.asarray(r)
        A, dA, q, _ = self._evaluate(r, xp)
        scale = r/xp.where(A > 0, A, 1.)
        h = scale*dA
        return xp.where(r < self.R, 0., h*(1-h)+2*r*scale*q)

    def moments(self, a, b, xp=np):
        """Intersect each cell with the pieces and add their exact moments."""
        knots, pieces = self._pieces
        edges = xp.asarray(np.r_[0., knots, np.inf])
        lo = xp.clip(xp.asarray(a)[..., None], edges[:-1], edges[1:])
        hi = xp.clip(xp.asarray(b)[..., None], edges[:-1], edges[1:])
        parts = _cubic_moments(lo, hi, xp.asarray(pieces), xp)
        return tuple(xp.sum(v, axis=-1) for v in parts)


_KINDS = dict(flared=Flared, fluted=Fluted, tabulated=Tabulated)


def describe(geometry):
    """Archive fields, including the original samples of a tabulated tube."""
    if geometry is None:
        return {}
    return dict(geometry_kind=type(geometry).__name__.lower(),
                **{"geometry_"+k: v if isinstance(v, tuple) else float(v)
                   for k, v in asdict(geometry).items() if v is not None})


def from_run(run):
    """Recover a tube from a result dictionary, npz archive or checkpoint settings."""
    if "geometry_kind" not in run:
        return None
    tube = _KINDS[str(run["geometry_kind"])]
    return tube(**{k: np.asarray(run["geometry_"+k], dtype=float).tolist()
                   for k in tube.__dataclass_fields__ if "geometry_"+k in run})


def add_options(parser):
    tube = parser.add_argument_group("flow tube area (spherical by default)")
    models = tube.add_mutually_exclusive_group()
    models.add_argument("--flared", type=float, metavar="SCALE",
                        help="Flared cylinder with break radius SCALE")
    models.add_argument("--fluted", type=float, nargs=3, metavar=("FACTOR", "CENTER", "WIDTH"),
                        help="Sigmoid change in solid angle by FACTOR, centered at CENTER with scale WIDTH")
    models.add_argument("--area-table", type=Path, metavar="FILE",
                        help="Two whitespace-separated columns of radius and area in code units")
    tube.add_argument("--omega", type=float, help="Solid angle at the wind source in steradians (default 4 pi)")


def parse_options(args, rsrc):
    if "area_table" in args:
        if "omega" in args:
            raise ValueError("--area-table determines the source area. Omit --omega")
        table = args.pop("area_table")
        if "out" in args:
            out = Path(args["out"])
            if out.suffix != ".npz":
                out = Path(str(out)+".npz")
            outputs = [out, out.with_suffix(".partial")]
            if args.get("history"):
                outputs.append(out.with_suffix(".hst"))
            if any(p.exists() and p.samefile(table) for p in outputs):
                raise ValueError("Choose an output name that preserves the area table")
        data = np.loadtxt(table, ndmin=2)
        if data.shape[1] != 2:
            raise ValueError("Use two columns of radius and area in --area-table")
        args["geometry"] = Tabulated(rsrc, *data.T)
        return
    omega = args.pop("omega", SPHERE)
    if "fluted" in args:
        args["geometry"] = Fluted(rsrc, *args.pop("fluted"), omega=omega)
    elif "flared" in args:
        args["geometry"] = Flared(rsrc, args.pop("flared"), omega=omega)
    elif omega != SPHERE:
        args["geometry"] = Fluted(rsrc, 1., rsrc, rsrc, omega=omega)
