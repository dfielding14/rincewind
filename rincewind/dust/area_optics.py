"""Optical cross-sections from grain count, projected area and mass.

On each size interval interpolate a grain's cross-section in the basis
1, a², a³. Its integral then requires just the three stored moments.
Moving grains at a shared boundary between adjacent bins leaves the
total cross-section unchanged.
"""
from jax import lax
import jax.numpy as jnp
import numpy as np

from .grain_area import shape, upper
from .optics import CrossSections, _sample


def _kernel(table, species, r, xp, groups=None):
    """Single-grain areas divided by 4πρ/3, in three positive channels."""
    absorb, scatter, pressure = _sample(table, species, r, r**3, groups, xp)
    half = .5*pressure
    return xp.stack((absorb, half, xp.maximum(scatter-half, 0.)), axis=-2)


def fit(model):
    """Tabulate three areas [cm²/grain] per interval, process and group.

    Endpoints reproduce the optical table at each edge. Fit the middle
    coefficient by least squares in mass opacity, uniform in log radius.
    The interval touching zero uses constant mass opacity.
    """
    edge = model.edges
    k = len(edge)-1
    table = []
    for species, rho in zip(model.material[::k], model.density[::k]):
        node = _kernel(model.optics, species, edge, np)
        middle = np.zeros_like(node[1:])
        for i in range(1, k):
            lo, hi = edge[i:i+2]
            r = np.geomspace(lo, hi, 129)
            x = (r-lo)/(hi-lo)
            a = (1.-x)**2*(hi+2.*r)/(hi+2.*lo)
            b = x*x*(lo+2.*r)/(lo+2.*hi)
            scale = (lo/r)**3
            z = (1.-a-b)*scale
            y = _kernel(model.optics, species, r, np)
            y -= a[:, None, None]*node[i]+b[:, None, None]*node[i+1]
            if z@z > 0.:
                middle[i] = np.maximum(0., np.einsum('i,ijk->jk', scale*z, y)/(z@z))
            else:
                middle[i] = .5*(node[i]+node[i+1])
        coeff = np.stack((node[:-1], middle, node[1:]), axis=1)
        table.append((4.*np.pi/3.)*rho*coeff)
    return np.stack(table)


def _weights(lo, hi, n, s, v):
    """Sums of two endpoint basis functions and their complement.

    The inputs n, s and v are sums of 1, r² and r³. For one grain
    of radius r the lower basis function is
    (hi-r)²(hi+2r) / [(hi-lo)²(hi+2lo)]. Exchange lo and hi
    for the upper one. Both have zero slope at the opposite end.
    Concavity of a² in a³ guarantees a nonnegative complement.
    """
    width = hi-lo
    t = (v-lo**3*n)/(width*(hi**2+lo*hi+lo**2))
    t = jnp.clip(t, 0., n)
    z = jnp.maximum((s-lo**2*n)/(width*(hi+lo))-t, 0.)
    left = 3.*hi*(hi+lo)/(width*(hi+2.*lo))
    right = 3.*lo*(hi+lo)/(width*(2.*hi+lo))
    # Roundoff can put moments of a monodisperse population just
    # outside their physical region. Keep every coefficient positive.
    a = jnp.minimum(left*z, n-t)
    b = jnp.minimum(right*z, t)
    return jnp.stack((n-t-a, a+b, t-b), axis=-1)


def opacities(model, grains, groups=None, *, cohort=False):
    """Total optical areas [cm²], optionally resolved by size cohort."""
    edges = jnp.asarray(model.edges)
    k = edges.size-1
    unit = (4.*jnp.pi/3.)*model.density
    n = shape(model, jnp.where(grains.mass > 0., grains.number, 0.))
    s = shape(model, grains.area/jnp.pi)
    v = shape(model, grains.mass/unit)
    table = jnp.asarray(model.area_optics)
    if groups is not None:
        groups = jnp.asarray(groups, dtype=int).reshape(-1)
        table = table[..., groups]
    weights = _weights(edges[:-1], edges[1:], n, s, v)

    # Larger grains in the last interval need a higher upper endpoint.
    # At the smallest admissible endpoint the moments fix two atoms.
    # Their radii remain unchanged when grains at the left edge move.
    count = n[..., -1]
    norm = jnp.where(count > 0., count, 1.)
    lo, hi = edges[-2], edges[-1]
    r = jnp.maximum(hi, upper(lo, s[..., -1]/norm, v[..., -1]/norm))
    share = (v[..., -1]-lo**3*count)/((r-lo)*(r*r+r*lo+lo*lo))
    extra = jnp.where(r > hi, jnp.clip(share, 0., count), 0.)
    base = jnp.stack((count-extra, 0.*count, 0.*count), axis=-1)
    weights = weights.at[..., -1, :].set(jnp.where(
        (r > hi)[..., None], base, weights[..., -1, :]))

    def overflow():
        area = _kernel(model.optics, model.material[::k], r, jnp, groups)
        return area*(unit[::k]*extra)[..., None, None]

    # Ordinary populations need only the precomputed coefficients.
    zero = jnp.zeros((*r.shape, 3, table.shape[-1]), jnp.result_type(r, table))
    tail = lax.cond(jnp.any(extra > 0.), overflow, lambda: zero)

    if cohort:
        total = jnp.einsum('...sij,sijpg->...sipg', weights, table)
        total = total.at[..., -1, :, :].add(tail)
        total = total.reshape((*grains.mass.shape, 3, table.shape[-1]))
    else:
        total = jnp.einsum('...sij,sijpg->...pg', weights, table)+tail.sum(-3)
    # Fit independent nonnegative channels to enforce -1 <= <cos θ> <= 1.
    absorb, half, rest = jnp.moveaxis(total, -2, 0)
    return CrossSections(absorb, half+rest, 2.*half)
