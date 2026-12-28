"""Conservative transport in grain radius for mixed populations."""

import jax.numpy as jnp

from .model import GrainState, radius


def _distribution(lo, hi, mean):
    """Match mean a³ with a nonnegative linear density and a point mass."""
    # In x = (a-lo)/(hi-lo), the linear density is 1+slope*(2*x-1).
    # Its third moment is flat + slope*tilt.
    flat = .25*(lo+hi)*(lo**2+hi**2)
    tilt = (hi-lo)*(.5*lo*hi+.15*(hi-lo)**2)
    slope = jnp.clip((mean-flat)/tilt, -1., 1.)
    moment = flat+slope*tilt
    edge = jnp.where(mean > flat, hi, lo)
    linear = jnp.clip((edge**3-mean)/(edge**3-moment), 0., 1.)
    # Cold accretion can move the mean beyond the original bin.
    outside = (mean > hi**3*(1.+1.e-14)) | (mean < lo**3*(1.-1.e-14))
    a = jnp.cbrt(jnp.where(mean > 0., mean, 1.))
    edge = jnp.where(outside & (mean > 0.), a, edge)
    return slope, linear, edge


def moments(model, grains):
    """First three moments of the number distribution in each cohort [cm^p]."""
    if model.area_optics is not None:
        from .grain_area import first
        factor = jnp.pi*jnp.where(grains.number > 0., grains.number, 1.)
        return first(model, grains), grains.area/factor, .75*grains.mass/(model.density*factor)
    if model.edges is None:
        a = radius(model, grains)
        return a, a**2, a**3
    species = model.size.size//(len(model.edges)-1)
    lo = jnp.tile(model.edges[:-1], species)
    hi = jnp.tile(model.edges[1:], species)
    unit = (4.*jnp.pi/3.)*model.density
    mean = grains.mass/(unit*jnp.where(grains.number > 0., grains.number, 1.))
    slope, linear, edge = _distribution(lo, hi, mean)
    first = .5*(lo+hi) + slope*(hi-lo)/6.
    square = (lo**2+lo*hi+hi**2)/3. + slope*(hi**2-lo**2)/6.
    return linear*first + (1.-linear)*edge, linear*square + (1.-linear)*edge**2, mean


def surface(model, grains):
    """Return area-weighted radius [cm] and projected area [cm²] per cohort."""
    if model.area_optics is not None:
        area = jnp.where(grains.mass > 0., grains.area, 0.)
        return .75*grains.mass/(model.density*jnp.where(area > 0., area, 1.)), area
    if model.edges is None:
        a = radius(model, grains)
        return a, jnp.pi*grains.number*a**2
    # A trace cohort can retain a tiny count after its mass underflows.
    # Treat it as empty before dividing mass by projected area.
    grains = grains._replace(number=jnp.where(grains.mass > 0., grains.number, 0.))
    _, square, mean = moments(model, grains)
    return mean/jnp.where(square > 0., square, 1.), jnp.pi*grains.number*square


def translate(model, grains, shift):
    """Add a signed increment [cm] to the grain radii and rebin.

    Each material has its own bins with the same seed radii as upper
    boundaries. Remove grains reaching zero. Integrate number and volume
    exactly over all donor/receiver overlaps, even for a large shift.
    """
    if model.area_optics is not None:
        from .grain_area import translate as shift_area
        return shift_area(model, grains, shift)
    lo, hi = model.edges[:-1], model.edges[1:]
    k = len(hi)

    def bins(x):
        return x.reshape((*x.shape[:-1], model.size.size//k, k))

    M, N, d = map(bins, jnp.broadcast_arrays(*grains, shift))
    unit = bins(model.density)*(4.*jnp.pi/3.)
    mean = M/(unit*jnp.where(N > 0., N, 1.))
    slope, linear, edge = _distribution(lo, hi, mean)

    # The last two axes index donor and receiver. The final bin also
    # holds grains that grew past the largest seed radius.
    top = jnp.where(hi == hi[-1], jnp.inf, hi)
    a = jnp.maximum(edge+d, 0.)[..., None]
    take = (a > lo) & (a <= top)
    count = ((1.-linear)*N)[..., None]*take
    volume = count*a**3

    low, high = lo[:, None], hi[:, None]
    left = jnp.maximum(low, lo-d[..., None])
    width = jnp.maximum(jnp.minimum(high, top-d[..., None])-left, 0.)
    b = .5*width
    a = left+d[..., None]+b
    share = width/(hi-lo)[:, None]
    x = jnp.clip((2.*(left+b)-low-high)/(hi-lo)[:, None], -1., 1.)
    f, t = 1.+slope[..., None]*x, slope[..., None]*share
    # Average (f+t*u)*(a+b*u)^3 for u uniform on [-1, 1].
    amount = (linear*N)[..., None]*share
    count += amount*f
    volume += amount*(f*a*(a*a+b*b) + t*b*(a*a+.2*b*b))
    mass = unit*jnp.maximum(volume.sum(axis=-2), 0.)
    number = jnp.where(mass > 0., count.sum(axis=-2), 0.)
    active = jnp.any(d != 0., axis=-1, keepdims=True)
    shape = (*M.shape[:-2], model.size.size)
    return GrainState(jnp.where(active, mass, M).reshape(shape),
                      jnp.where(active, number, N).reshape(shape))
