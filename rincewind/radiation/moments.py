"""Pointwise angular moments for transparent, isotropically emitting shells."""

import numpy as np


def _span(r, a, b):
    """Mean path through one side of r. Endpoint b is closer to r than a."""
    width = abs(b - a)
    gap = abs(b - r)
    # Integrate s/(2r) log[(s+r)/|s-r|] ds. Combine the endpoint
    # logarithms before subtraction to retain accuracy for thin shells.
    log_a = np.log1p(2 * np.minimum(a, r) / abs(a - r))
    log_ratio = np.log1p(2 * r * width / ((r + a) * np.where(gap > 0, gap, r)))
    path = width / 2 + (width * (a + b) * log_a - gap * (b + r) * log_ratio) / (4 * r)

    # Far from an interior shell the two terms almost cancel. Integrate
    # the series for x*atanh(x), x = s/r, term by term instead.
    far = b < 0.1 * r
    if np.any(far):
        x, y = a[far] / r, b[far] / r
        powers, mean = np.ones_like(x), np.zeros_like(x)
        for m in range(2, 17, 2):
            # (y**(m+1) - x**(m+1))/(y-x), without subtracting close powers.
            powers = y**m + x**m + x*y*powers
            mean += powers / ((m - 1) * (m + 1))
        path[far] = width[far] * mean
    return path


def thin_moments(edges, shells, radius):
    """Return the mean intensity J and radial moment H at specified radii.

    Supply shell edges [N+1] and sample radii in cm, with isotropic photon
    rates per shell [N] or [N,G] in photons/s. Both moments have units
    photons/cm²/s/sr and shape radius.shape + shells.shape[1:].
    A single radius returns one spectrum. Use 4πJ for photoionization
    and 4πH for the net outward flux.

    Emission is uniform per volume within each transparent shell.
    The samples may include the center, shell faces or exterior points.
    A central cavity, if present, transmits light. For an isotropic
    incident background add its intensity to J only.
    """
    edges, shells, radius = (np.asarray(x, float) for x in (edges, shells, radius))
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0)
            or shells.ndim not in (1, 2) or shells.shape[0] != edges.size - 1
            or not shells.size or not radius.size):
        raise ValueError("Need increasing edges [N+1], rates [N] or [N,G] and sample radii")
    if any(not np.all(np.isfinite(x) & (x >= 0)) for x in (edges, shells, radius)):
        raise ValueError("Radii and photon rates must be finite and nonnegative")

    a, b = edges[:-1], edges[1:]
    volume = (4*np.pi/3) * (b - a) * (a*a + a*b + b*b)
    emission = shells.reshape(len(a), -1) / (4*np.pi*volume[:, None])
    J = np.empty((radius.size, emission.shape[1]))
    H = np.zeros_like(J)
    for i, r in enumerate(radius.flat):
        if r == 0:
            J[i] = (b - a) @ emission
            continue
        # A shell straddling the observer contributes from both sides.
        mid = np.clip(r, a, b)
        inner, outer = a < r, b > r
        path = np.zeros_like(a)
        path[inner] = _span(r, a[inner], mid[inner])
        path[outer] += _span(r, b[outer], mid[outer])
        J[i] = path @ emission
        # Only the enclosed luminosity contributes to the net radial flux.
        enclosed = (mid - a) * (mid*mid + mid*a + a*a) / (3*r*r)
        H[i] = enclosed @ emission
    shape = radius.shape + shells.shape[1:]
    return J.reshape(shape), H.reshape(shape)
