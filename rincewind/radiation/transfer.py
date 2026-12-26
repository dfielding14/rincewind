"""Steady spherical transport with pure absorption and no incident background."""

from itertools import chain
from typing import NamedTuple

import numpy as np
from scipy.special import roots_jacobi


class Field(NamedTuple):
    """First index selects central starlight (0) or shell emission (1)."""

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
    a, b = faces[:-1, None], faces[1:, None]
    # Split at each tangent. Change variables to p² = b² - (b²-a²) u²
    # so the last segment length varies smoothly as u goes to zero.
    # Gauss-Jacobi weights integrate 2u du on [0, 1], proportional to area.
    x, w = roots_jacobi(rays, 0, 1)
    u = (x + 1) / 2
    area = (b - a) * (b + a)
    return np.repeat(b, rays), (area * u**2).ravel(), (area * w/2).ravel()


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


def transport(edges, opacity, stars, shells, *, rays=0):
    """Transfer photon rates through spherical, piecewise homogeneous gas.

    Supply radii [N+1] in cm, absorption coefficients [N,G] in cm⁻¹,
    central photon rates [G] and shell photon rates [N,G] in photons/s.
    Multiply Field.path by opacity for the absorbed rates or divide by shell
    volume for the angle-integrated photon flux, even at zero opacity.

    Starlight travels radially from a point. Positive `rays` sets the number
    of quadrature nodes per impact-parameter annulus for isotropic emission.
    With `rays=0`, all shell photons travel radially, born uniformly in
    radius and equally in each direction. This cheaper approximation can
    strongly overestimate illumination near the center. The central cavity
    transmits incident photons to the opposite side in both models.
    """
    edges, opacity, stars, shells = (np.asarray(a, dtype=float)
                                      for a in (edges, opacity, stars, shells))
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0)
            or stars.ndim != 1 or stars.size == 0
            or opacity.shape != (edges.size-1, stars.size) or shells.shape != opacity.shape):
        raise ValueError("Need increasing edges [N+1], stars [G], opacity and shells [N,G]")
    if any(not np.all(np.isfinite(a) & (a >= 0)) for a in (edges, opacity, stars, shells)):
        raise ValueError("Radii, opacity and photon rates must be finite and nonnegative")
    if not isinstance(rays, (int, np.integer)) or rays < 0:
        raise ValueError("rays must be a nonnegative integer")

    width = np.diff(edges)[:, None]
    tau = opacity * width
    incoming, local = _weights(tau)
    faces = np.vstack((stars, stars * np.exp(-tau.cumsum(axis=0))))
    path = np.zeros((2, *shells.shape))
    escaped = np.zeros((2, stars.size))
    path[0] = faces[:-1] * (width * incoming)
    escaped[0] = faces[-1]
    if shells.any():
        if rays:
            path[1], escaped[1] = _chords(edges, opacity, shells, rays)
        else:
            path[1], escaped[1] = _radial(width, tau, incoming, local, shells)
    return Field(path, escaped)
