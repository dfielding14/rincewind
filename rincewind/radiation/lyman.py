"""Lyα diffusion in a static, optically thick hydrogen sphere."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.special import erf, wofz

from .atoms import K_B, M_H


class Transfer(NamedTuple):
    """Fractions and expectation values per photon born in the cloud."""

    speed: np.ndarray       # Absolute velocity offset, bin edges [cm/s]
    spectrum: np.ndarray    # Escaping fraction in each bin, both wings together
    absorbed: np.ndarray    # Continuum absorption by receiving layer
    converted: np.ndarray   # Destruction during line interactions by layer
    path: np.ndarray        # Mean distance traveled in each layer / cloud radius
    encounters: np.ndarray  # Mean number of line interactions in each layer
    a_tau: np.ndarray       # Voigt parameter times radial line depth per layer

    @property
    def escape(self):
        return self.spectrum.sum()


def _diffuse(space, freq, loss, source):
    """Solve on a radius × frequency grid with reflecting unconnected faces."""
    # A link of strength g contributes g * (J_here - J_neighbor).
    nx = loss.shape[1]
    diag = loss.copy()
    diag[:-1] += space
    diag[1:] += space
    diag[:, :-1] += freq
    diag[:, 1:] += freq
    r = -space.ravel()
    x = -np.pad(freq, ((0, 0), (0, 1))).ravel()[:-1]
    matrix = diags([r, x, diag.ravel(), x, r], [-nx, -1, 0, 1, nx], format="csc")
    solve = splu(matrix).solve
    J = solve(source.ravel()).reshape(diag.shape)

    # At large line depths the diagonal can round away a small loss.
    # Refine using equal and opposite face currents to preserve photon count.
    residual = source - loss * J
    fr = space * np.diff(J, axis=0)
    fx = freq * np.diff(J, axis=1)
    residual[:-1] += fr
    residual[1:] -= fr
    residual[:, :-1] += fx
    residual[:, 1:] -= fx
    return J + solve(residual.ravel()).reshape(J.shape)


def sphere(column, temperature, absorption, *, dispersion=0., conversion=0.,
           edges=(0., 1.), source=None, central=False, samples=(32, 84)):
    """Estimate Lyα escape and absorption from a static sphere.

    Supply H I column [cm⁻²], temperature [K] and true continuum absorption
    depth across each layer along a radius. Scalars apply to every layer.
    Optional dispersion is the microscopic 1D rms velocity [cm/s].
    Conversion is the destruction probability per line interaction.

    Edges are fractional radii from 0 to 1. Source gives relative photon
    rates per layer, each distributed uniformly in volume. The default is
    uniform throughout. Alternatively, set central=True for a point source.

    This diffusion approximation requires very opaque gas. Inspect a_tau,
    especially in emitting skins. See docs/lyman.md for limits and tests.
    Samples gives radial cells per layer and velocity bins in one wing.
    """
    edge = np.asarray(edges, float)
    if (edge.ndim != 1 or edge.size < 2 or edge[0] != 0. or edge[-1] != 1.
            or not np.all(np.diff(edge) > 0.)):
        raise ValueError("Layer edges must increase from zero to one")
    width = np.diff(edge)

    def layers(value):
        x = np.broadcast_to(np.asarray(value, float), width.shape)
        if not np.all(np.isfinite(x) & (x >= 0.)):
            raise ValueError("Layer parameters must be finite and nonnegative")
        return x

    N, T, dust, sigma, p = map(layers, (column, temperature, absorption, dispersion, conversion))
    if (N == 0.).any() or (T == 0.).any() or (p > 1.).any():
        raise ValueError("Need positive columns, temperatures and a valid loss probability")
    power = np.diff(edge**3) if source is None else layers(source)
    if not 0. < power.sum() < np.inf or (central and source is not None):
        raise ValueError("Supply positive total emission or choose a central source")
    nr, nx = samples
    if any(not isinstance(n, (int, np.integer)) or n < 4 for n in (nr, nx)):
        raise ValueError("Use at least four cells in each direction")

    # Radial cells accumulate at each layer boundary. Omit a common 4π.
    t = np.arange(nr) / nr
    r = edge[:-1, None] + width[:, None] * t**2 * (3. - 2. * t)
    r = np.r_[r.ravel(), 1.]
    volume = np.diff(r**3) / 3.
    layer = np.repeat(np.arange(width.size), nr)
    emission = (power / power.sum() / np.diff(edge**3))[layer] * 3. * volume
    if central:
        emission[:] = 0.
        emission[0] = 1.

    # Use the narrowest Doppler width as the unit of velocity offset.
    b = np.sqrt(2. * (K_B * T / M_H + sigma**2))
    a = 4.72e-4 * (1.285e6 / b)
    tau = 5.88e-14 * (1.285e6 / b) * N
    w = b[:, None] / b.min()
    far = 4. * (w.max() + np.cbrt(np.sum(a * tau * w[:, 0]**3)))
    x = 4. * np.expm1(np.linspace(0., np.log1p(far / 4.), nx + 1))
    xc = .5 * (x[1:] + x[:-1])
    dx = np.diff(x)

    def line(y):
        return (tau / width)[:, None] * wofz(y / w + 1j * a[:, None]).real

    # Spatial links add half-cell diffusion resistances in series.
    continuum = (dust / width)[layer, None]
    opacity = line(xc)[layer]
    half = 1.5 * np.diff(r)[:, None] * (opacity + continuum)
    space = r[1:-1, None]**2 * dx / (half[1:] + half[:-1])
    surface = dx / (2. + half[-1])
    D = .5 * w**2 * line(x[1:-1]) * (1. - p[:, None])
    freq = volume[:, None] * D[layer] / np.diff(xc)

    measure = volume[:, None] * dx
    loss = measure * (continuum + p[layer, None] * opacity)
    loss[-1] += surface
    birth = emission[:, None] * np.diff(erf(x / w), axis=1)[layer]
    J = _diffuse(space, freq, loss, birth)
    if not np.all(J >= 0.) or not abs(np.sum(J * loss) - 1.) < 1.e-7:
        raise ArithmeticError("Lyα diffusion failed to conserve positive photon counts")
    path = (J * measure).reshape(-1, nr, nx).sum(axis=(1, 2))
    hits = (J * measure * opacity).reshape(-1, nr, nx).sum(axis=(1, 2))
    return Transfer(x * b.min(), J[-1] * surface, path * dust / width, p * hits,
                    path, hits, a * tau)
