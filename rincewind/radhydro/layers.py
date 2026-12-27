"""Instantaneous true absorption inside a sphere with concentric layers."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .rays import weights


class Layers(NamedTuple):
    fraction: np.ndarray  # layer volume / sphere volume, center first
    area: np.ndarray      # ray area / projected sphere area
    length: np.ndarray    # half-ray length in each layer / sphere diameter


def geometry(fractions, order=4, *, xp=np):
    """Chord quadrature for positive relative layer volumes, center first.

    Use xp=jnp inside a jit or vmap over varying, prevalidated volumes.
    Each projected annulus has 'order' rays. Rescale their segment lengths
    per layer to integrate the layer volume exactly.
    """
    if not isinstance(order, int) or order < 2:
        raise ValueError("Need at least two rays per annulus")
    f = xp.asarray(fractions, float)
    if f.ndim != 1 or not f.size:
        raise ValueError("Expected one relative volume per layer")
    if xp is np and not np.all(np.isfinite(f) & (f > 0)):
        raise ValueError("Layer volumes must be positive and finite")
    f = f/f.sum()
    outer = xp.cbrt(xp.cumsum(f))
    inner = xp.concatenate((xp.zeros(1), outer[:-1]))
    # Annular area in units of pi R^2. Avoid subtracting nearly equal radii.
    area = f*(outer+inner)/(outer**2+outer*inner+inner**2)
    q, w = np.polynomial.legendre.leggauss(order)
    mu = .5*(q+1)
    # Within annulus j the half-chord to its outer surface is proportional
    # to mu. The projected area measure is 2 mu dmu on [0, 1].
    sky = (area[:, None]*(w*mu)).ravel()
    i, j = xp.indices((f.size, f.size))
    gap = xp.cumsum(xp.where(i > j, area[:, None], 0.), axis=0)
    chord = xp.sqrt(gap[..., None]+area[None, :, None]*mu**2)
    start = xp.concatenate((xp.zeros_like(chord[:1]), chord[:-1]))
    path = xp.where((i > j)[..., None], area[:, None, None]/(chord+start), 0.)
    path = xp.where((i == j)[..., None], chord, path).reshape((f.size, -1))
    length = path*(f/(3*(path@sky)))[:, None]
    return Layers(f, sky, length)


class Exposure(NamedTuple):
    eta: jax.Array      # dimensionless external attenuation and own escape
    own: jax.Array      # multiply by diameter / total volume for cm^-2 s^-1
    escaped: jax.Array  # photons/s per group from all internal sources


def transfer(grid, tau, luminosity):
    """Return mean exposures for an unresolved, spherically stratified cloud.

    tau = 2R times each layer's local gas + dust absorption coefficient.
    luminosity counts isotropically emitted photons/s in each whole layer.
    Both arrays have shape (..., layer, group). For clouds of the same kind,
    use their summed luminosity and summed volume V with individual radius R.

    Mean scalar photon flux = eta * incident_scalar + (2R/V) * own.
    Mean vector photon flux = eta * incident_vector. Multiply each by the
    absorber's unshielded area for its absorption and momentum (in E/c).
    """
    k = jnp.moveaxis(tau, -2, 0)
    L = jnp.moveaxis(luminosity, -2, 0)
    dtype = jnp.result_type(k, L, grid.area)
    sky = jnp.ones((*k.shape[1:-1], grid.area.size, k.shape[-1]), dtype=dtype)
    layers = grid.length, grid.fraction, k, L

    def cross(incoming, layer):
        external, own = incoming
        length, fraction, opacity, emitted = layer
        ds = length[:, None]
        t = ds*opacity[..., None, :]
        p, e, local = weights(t)
        # Keep the transparent-limit derivative of the incoming path.
        e = jnp.where(t < 1.e-3, 1-t*local, e)
        born = (ds/fraction)*emitted[..., None, :]
        outgoing = p*external, p*own + e*born
        volume = 1.5*length*grid.area/fraction
        means = volume @ (e*external), volume @ (e*own + local*born)
        return outgoing, means

    start = sky, jnp.zeros_like(sky)
    middle, near = jax.lax.scan(cross, start, layers, reverse=True)
    _, far = jax.lax.scan(cross, middle, layers)
    eta, own = (jnp.moveaxis(a+b, 0, -2) for a, b in zip(near, far))
    # Reverse each inward path to get escape from the corresponding emitter.
    return Exposure(eta, own, (eta*luminosity).sum(axis=-2))
