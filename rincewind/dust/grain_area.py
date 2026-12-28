"""Conservative translation of binned grain masses, counts and projected areas."""

from typing import NamedTuple

from jax import lax
import jax.numpy as jnp

from .model import AreaState
from .sizes import _distribution


class Profile(NamedTuple):
    """Normalized number distribution within each material and bin."""

    lo: jnp.ndarray
    hi: jnp.ndarray
    polynomial: tuple  # constant, slope and curvature on [-1, 1]
    points: tuple      # (radius, fraction of grains) at each discrete radius


def shape(model, x):
    """Expose the material and radius axes of a flat array of cohorts."""
    n = len(model.edges)-1
    return x.reshape(*x.shape[:-1], model.size.size//n, n)


def ratio(x, y):
    return x/jnp.where(y > 0., y, 1.)


def upper(lo, mean_square, mean_cube):
    """Smallest upper radius compatible with both moments and the lower edge."""
    # A pair of radii l and h has (V-l S)/(S-l²) = h²/(h+l).
    x = jnp.maximum(0., ratio(mean_cube-lo*mean_square, mean_square-lo**2))
    return .5*(x+jnp.sqrt(x*(x+4.*lo)))


def _linear(lo, square, cube):
    """Blend the linear density with a point or endpoints to match the area.

    All radii are in units of the upper edge. At fixed mean volume, the
    largest possible area comes from a single radius. Grains split between
    the two endpoints give the smallest possible area.
    """
    tilt, continuous, edge = _distribution(lo, 1., cube)
    base = continuous*((1.+lo+lo**2)/3.+tilt*(1.-lo**2)/6.) + (1.-continuous)*edge**2
    high = jnp.cbrt(cube)**2
    right = (cube-lo**3)/(1.-lo**3)
    low = lo**2 + right*(1.-lo**2)
    point = square >= high*(1.-32.*jnp.finfo(square.dtype).eps)
    single = jnp.where(point, 1., jnp.clip(ratio(square-base, high-base), 0., 1.))
    split = jnp.where(point, 0., jnp.clip(ratio(base-square, base-low), 0., 1.))
    rest = 1.-single-split
    tail = rest*(1.-continuous)
    left = split*(1.-right) + jnp.where(edge == lo, tail, 0.)
    right = split*right + jnp.where(edge == lo, 0., tail)
    return rest*continuous, tilt, (left, right, single)


def _quadratic(lo, square, cube, continuous, tilt):
    """Use a smooth density wherever it fits both moments and stays positive."""
    # In coordinate y on [-1, 1], solve for b and c in
    # 1 + b y + c (3 y² - 1)/2. Orthogonality fixes the count.
    mid, half = .5*(1.+lo), .5*(1.-lo)
    s = square - mid**2 - half**2/3.
    v = cube - mid*(mid**2 + half**2)
    b = (3.*mid*s-v)/(half*(mid**2-half**2/5.))
    c = (7.5*s-5.*mid*half*b)/half**2
    minimum = jnp.where(abs(b) >= 3.*c, 1.+c-abs(b), 1.-.5*c-ratio(b*b, 6.*c))
    # A smooth density can touch zero at a boundary or internal minimum.
    positive = minimum >= -32.*jnp.finfo(square.dtype).eps

    # Both the linear profile with its points and this quadratic have
    # the desired moments. Blend them with nonnegative Bernstein
    # coefficients, a sufficient condition for a positive density.
    def limit(linear, quadratic):
        return jnp.where(quadratic < 0., ratio(linear, linear-quadratic), 1.)

    f = limit(continuous, 1.-2.*c)
    f = jnp.minimum(f, limit(continuous*(1.-tilt), 1.-b+c))
    f = jnp.minimum(f, limit(continuous*(1.+tilt), 1.+b+c))
    f = jnp.where(positive, 1., f)
    base = (1.-f)*continuous
    return (base+f, base*tilt+f*b, f*c), 1.-f


def profile(model, grains):
    """Reconstruct a nonnegative distribution with the supplied moments."""
    unit = (4.*jnp.pi/3.)*model.density
    square = shape(model, ratio(grains.area, jnp.pi*grains.number))
    cube = shape(model, ratio(grains.mass, unit*grains.number))
    lo, hi = jnp.asarray(model.edges[:-1]), jnp.asarray(model.edges[1:])
    last = upper(lo[-1], square[..., -1], cube[..., -1])
    hi = jnp.broadcast_to(hi, cube.shape).at[..., -1].set(jnp.maximum(last, hi[-1]))
    l = lo/hi
    v = jnp.clip(cube/hi**3, l**3, 1.)
    s = jnp.clip(square/hi**2, l**2, 1.)
    continuous, tilt, points = _linear(l, s, v)
    poly, remain = _quadratic(l, s, v, continuous, tilt)
    lower, higher, single = (remain*w for w in points)

    # Avoid reconstructing grains of radius zero in the first bin.
    # Take that point (fraction f) and fraction f of everything else.
    # Their combined mean moments are s/(2-f) and v/(2-f).
    # Redistribute this subset between a positive radius and the upper edge.
    f = jnp.where(l == 0., lower, 0.)
    x = jnp.maximum(0., ratio(s-v, 2.-f-s))
    a = .5*(x+jnp.sqrt(x*(x+4.)))
    right = jnp.clip(ratio(v/(2.-f)-a**3, 1.-a**3), 0., 1.)
    portion = f*(2.-f)
    lower = jnp.where(f > 0., portion*(1.-right), lower)
    higher = (1.-f)*higher + portion*right
    left = jnp.where(f > 0., hi*a, lo)
    points = ((left, lower), (hi, higher), (hi*jnp.cbrt(v), (1.-f)*single))
    return Profile(lo, hi, tuple((1.-f)*x for x in poly), points)


def first(model, grains):
    """Mean radius [cm] used by the exact cubic growth budget."""
    lo, hi, (c, b, _), points = profile(model, grains)
    r = .5*c*(lo+hi) + b*(hi-lo)/6.
    mean = (r+sum(a*w for a, w in points)).reshape(grains.mass.shape)
    return jnp.where(grains.mass > 0., mean, 0.)


def _overlap(lo, hi, end, d, poly):
    """Integrate the smooth component between each pair of size bins."""
    low, high, delta = lo[..., None], hi[..., None], d[..., None]
    start = jnp.maximum(low, lo-delta)
    width = jnp.maximum(0., jnp.minimum(high, end-delta)-start)
    # Restrict the quadratic to this interval. In the donor coordinate
    # on [-1, 1], the overlap has center y and half-width t.
    y = jnp.clip((2.*start+width-low-high)/(high-low), -1., 1.)
    t = width/(high-low)
    c, b, f = (p[..., None] for p in poly)
    mean = c+b*y+.5*f*(3.*y*y+t*t-1.)
    slope = t*(b+3.*f*y)
    bend = f*t*t
    # The final radius is r + z u for -1 <= u <= 1.
    z = width/2.
    r = start+delta+z
    square = mean*(r*r+z*z/3.) + (2./3.)*slope*r*z + (2./15.)*bend*z*z
    cube = mean*r*(r*r+z*z) + slope*z*(r*r+z*z/5.) + .4*bend*r*z*z
    return tuple(t*jnp.maximum(m, 0.) for m in (mean, square, cube))


def _redistribute(distribution, n, d, end):
    """Rows are donors and columns are receivers."""
    lo, hi, poly, points = distribution
    count, square, cube = _overlap(lo, hi, end, d, poly)
    for radius, share in points:
        a = jnp.maximum(radius+d, 0.)[..., None]
        w = share[..., None]*((a > lo) & (a <= end))
        count, square, cube = count+w, square+w*a**2, cube+w*a**3
    return tuple((n[..., None]*m).sum(-2) for m in (count, square, cube))


def translate(model, grains, shift):
    """Shift radii, removing grains that cross zero. Integrate each overlap."""
    mass, number, area, shift = jnp.broadcast_arrays(*grains, shift)
    old = AreaState(mass, number, area)
    n = shape(model, jnp.where(shift != 0., number, 0.))
    d = shape(model, shift)
    end = jnp.asarray(model.edges[1:]).at[-1].set(jnp.inf)
    # Reconstruct once per donor. Only distribute when some sizes change.
    bins = profile(model, old)
    zero = jnp.zeros(n.shape, dtype=jnp.result_type(n, d, bins.hi))
    count, square, cube = lax.cond(jnp.any(n > 0.), _redistribute,
                                   lambda *_: (zero, zero, zero), bins, n, d, end)

    unit = (4.*jnp.pi/3.)*model.density
    updated = (unit*cube.reshape(mass.shape), count.reshape(mass.shape),
               jnp.pi*square.reshape(mass.shape))
    mass, number, area = (x+jnp.where(shift == 0., y, 0.) for x, y in zip(updated, old))
    return AreaState(mass, jnp.where(mass > 0., number, 0.), jnp.where(mass > 0., area, 0.))
