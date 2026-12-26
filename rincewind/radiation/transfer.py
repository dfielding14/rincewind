"""Steady spherical transport with pure absorption and no incident background."""

from itertools import chain
from typing import NamedTuple

import numpy as np
from scipy.special import roots_jacobi, roots_legendre


class Field(NamedTuple):
    """First index selects starlight (0) or cooling emission (1)."""

    path: np.ndarray     # photons cm/s, [source, shell, group]
    escaped: np.ndarray  # photons/s, [source, group]


def _weights(tau):
    """Mean paths in units of segment length, for incoming and local photons."""
    safe = np.where(tau == 0, 1., tau)
    incoming = np.where(tau == 0, 1., -np.expm1(-tau) / safe)
    # Local photons start uniformly along the segment. Their escaping fraction
    # equals 'incoming'. Expand (1 - incoming)/tau near zero to avoid cancellation.
    t = np.minimum(tau, 1.e-3)
    local = np.where(tau < 1.e-3, .5 - t*(1/6 - t*(1/24 - t/120)),
                     (1 - incoming) / safe)
    return incoming, local


def _radial(width, tau, incoming, local, shells):
    """One diameter, with half the photons born on each crossing."""
    transmission = np.exp(-tau)
    emitted = .5 * shells * incoming
    entering = np.empty_like(shells)
    beam = np.zeros(shells.shape[1])
    for i in reversed(range(len(shells))):
        entering[i] = beam
        beam = beam * transmission[i] + emitted[i]
    for i in range(len(shells)):
        entering[i] += beam
        beam = beam * transmission[i] + emitted[i]
    path = width * (incoming * entering + local * shells)
    return path, beam


def _annuli(edges, rays):
    """Impact parameters p, represented by the outer face b and height²=b²-p²."""
    faces = edges if edges[0] == 0 else np.r_[0., edges]
    a, b = faces[:-1], faces[1:]
    area = (b - a) * (b + a)

    # Grazing rays can dominate the mean path in a thin shell. When it
    # borders a wide annulus, subdivide that annulus near the shared face.
    # The thin shell's half chord changes rapidly at height² ~ area[i+1].
    base = area.copy()
    extra_rim, extra_area = [], []
    for i in np.flatnonzero(area[:-1] > 3*area[1:]):
        n = int(np.ceil(np.log2(area[i] / area[i+1]))) + 2
        bands = area[i] * 2.**-np.arange(1, n+1)
        base[i] = bands[-1]
        extra_rim.extend([b[i]] * n)
        extra_area.extend(bands)

    # Split at each tangent. Change variables to p² = b² - (b²-a²) u²
    # so the last segment length varies smoothly as u goes to zero.
    # Gauss-Jacobi weights integrate 2u du on [0, 1], proportional to area.
    x, w = roots_jacobi(rays, 0, 1)
    u = (x + 1) / 2
    height2 = base[:, None] * u**2
    weight = base[:, None] * w/2
    if extra_area:
        # Each additional band covers height² from A to 2A. Integrate
        # over height/sqrt(A) on [1, sqrt(2)] with area measure 2A u du.
        x, w = roots_legendre(rays)
        width = np.sqrt(2.) - 1.
        u = 1 + width * (x + 1) / 2
        A = np.asarray(extra_area)[:, None]
        b = np.r_[b, extra_rim]
        order = np.argsort(b)
        b = b[order]
        height2 = np.vstack((height2, A*u**2))[order]
        weight = np.vstack((weight, A*u*w*width))[order]
    return np.repeat(b, rays), height2.ravel(), weight.ravel()


def _chords(edges, opacity, shells, rays):
    """Sweep parallel beams from the far surface to the near surface."""
    rim, height2, area = _annuli(edges, rays)
    beam = np.zeros((len(rim), shells.shape[1]))
    path = np.zeros_like(shells)
    layers = range(len(shells))
    for i in chain(reversed(layers), layers):
        a, b = edges[i:i+2]
        count = rim.searchsorted(b, side="right")
        r, h = rim[:count], height2[:count]
        # Distances from the plane of closest approach to the two faces.
        # Rationalize their difference in very thin shells.
        outer = np.sqrt((b-r)*(b+r) + h)
        inner = np.sqrt(np.maximum(0., (a-r)*(a+r) + h))
        length = np.where(r > a, outer, (b-a)*(b+a)/(outer+inner))
        volume = area[:count] * length
        # Spherical symmetry makes all viewing directions equivalent. Split
        # the exact shell photon rate by volume, including both half chords.
        source = (.5 * volume / volume.sum())[:, None] * shells[i]
        distance = length[:, None]
        tau = distance * opacity[i]
        incoming, local = _weights(tau)
        active = beam[:count]
        path[i] += (distance * (active * incoming + source * local)).sum(axis=0)
        active *= np.exp(-tau)
        active += source * incoming
    return path, beam.sum(axis=0)


def transport(edges, opacity, stars, shells, *, rays=2):
    """Transfer photon rates through spherical, piecewise homogeneous gas.

    Supply radii [N+1] in cm, absorption coefficients [N,G] in cm⁻¹,
    stellar photon rates [G] or [N,G] and cooling photon rates [N,G] in photons/s.
    Multiply Field.path by opacity for the absorbed rates or divide by shell
    volume for the angle-integrated photon flux, even at zero opacity.

    With stars [G], starlight travels radially from a point. With stars [N,G],
    treat starlight as distributed emission like the cooling light. Positive
    `rays` sets the quadrature order per annulus for isotropic emission.
    With `rays=0`, all distributed photons travel radially, born uniformly in
    radius and equally in each direction. This cheaper approximation can
    strongly overestimate illumination near the center. The central cavity
    transmits incident photons to the opposite side in both models.
    """
    edges, opacity, stars, shells = (np.asarray(a, dtype=float)
                                      for a in (edges, opacity, stars, shells))
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0)
            or opacity.ndim != 2 or not opacity.size or opacity.shape[0] != edges.size-1
            or shells.shape != opacity.shape or stars.shape not in (opacity.shape[1:], opacity.shape)):
        raise ValueError("Need increasing edges [N+1], stars [G] or [N,G], opacity and shells [N,G]")
    if any(not np.all(np.isfinite(a) & (a >= 0)) for a in (edges, opacity, stars, shells)):
        raise ValueError("Radii, opacity and photon rates must be finite and nonnegative")
    if not isinstance(rays, (int, np.integer)) or rays < 0:
        raise ValueError("rays must be a nonnegative integer")

    width = np.diff(edges)[:, None]
    tau = opacity * width
    incoming, local = _weights(tau)
    path = np.zeros((2, *shells.shape))
    escaped = np.zeros((2, shells.shape[1]))
    for index, source in enumerate((stars, shells)):
        if not source.any():
            continue
        if source.ndim == 1:
            faces = np.vstack((source, source * np.exp(-tau.cumsum(axis=0))))
            path[index] = faces[:-1] * (width * incoming)
            escaped[index] = faces[-1]
        elif rays:
            path[index], escaped[index] = _chords(edges, opacity, source, rays)
        else:
            path[index], escaped[index] = _radial(width, tau, incoming, local, source)
    return Field(path, escaped)
