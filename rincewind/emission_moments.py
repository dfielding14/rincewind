"""Intrinsic line powers and Doppler moments of non-equilibrium gas."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairSummary:
    """Gaussian temperatures [K], pair weights and two packed velocity matrices.

    Both matrices use the order np.triu_indices(len(weight)). Drift is
    symmetric. Residual is an upper triangular factor of a variance.
    """

    temperature: np.ndarray
    weight: np.ndarray
    drift: np.ndarray
    residual: np.ndarray


def _quadrature(temperature, weight, nodes):
    """Return Gaussian temperatures, weights and an orthonormal nodal basis."""
    total = weight.sum()
    if not np.isfinite(total):
        raise ValueError("Rescale the pair weights to keep their sum finite")

    # Keep even very rare temperatures and exact thresholds when they fit.
    unique, group = np.unique(temperature, return_inverse=True)
    if len(unique) <= nodes:
        sums = np.bincount(group, weight)
        Q = np.zeros((len(weight), len(unique)))
        Q[np.arange(len(weight)), group] = np.sqrt(weight) / np.sqrt(sums[group])
        return unique, sums, Q

    # Generate weighted orthogonal polynomials by multiplying by x.
    # Two projection passes retain orthogonality for clustered temperatures.
    logT = np.log10(temperature)
    origin = logT[weight.argmax()]
    x = logT - origin
    basis = [np.sqrt(weight) / np.sqrt(total)]
    diagonal, off_diagonal = [], []
    for j in range(nodes):
        z = x * basis[j]
        diagonal.append(z @ basis[j])
        if j + 1 == nodes:
            break
        tolerance = 16 * np.finfo(float).eps * np.linalg.norm(z)
        for _ in range(2):
            for col in basis:
                z -= (col @ z) * col
        norm = np.linalg.norm(z)
        if norm <= tolerance:
            break
        basis.append(z / norm)
        off_diagonal.append(norm)

    matrix = np.diag(diagonal) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    xq, vectors = np.linalg.eigh(matrix)
    # Choose signs so that sqrt(weight) has nonnegative nodal coordinates.
    vectors[:, vectors[0] < 0] *= -1
    T = 10.0 ** np.clip(origin + xq, logT.min(), logT.max())
    return T, (np.sqrt(total) * vectors[0])**2, np.column_stack(basis) @ vectors


def summarize(temperature, pairs, velocity, dispersion=0.0, *, nodes=6):
    """Summarize one parent charge in one gas selection without a line table.

    Use temperatures in K and pair weights equal to the number of parent
    ions times the local electron density. Velocity and local rms dispersion
    must use the same units. Inputs broadcast together. Zero pairs contribute
    nothing. The result uses at most nodes * (nodes + 3) numbers.
    """
    if not isinstance(nodes, (int, np.integer)) or nodes < 1:
        raise ValueError("Choose a positive integer number of nodes")
    T, w, v, s = np.broadcast_arrays(
        *[np.asarray(y, float) for y in (temperature, pairs, velocity, dispersion)]
    )
    if np.any(~np.isfinite(w) | (w < 0)):
        raise ValueError("Expected finite, nonnegative pair weights")
    T, w, v, s = [y[w > 0] for y in (T, w, v, s)]
    if not len(w):
        return PairSummary(T, w, v, s)
    if (np.any(T <= 0) or np.any(s < 0)
            or not all(np.isfinite(y).all() for y in (T, v, s))):
        raise ValueError("Occupied gas needs positive T, nonnegative dispersion and finite data")

    Tq, wq, Q = _quadrature(T, w, nodes)
    reference = v[w.argmax()]
    motion = (v - reference)[:, None] * Q
    drift = Q.T @ motion
    # The projected and residual parts are orthogonal. Store a factor
    # of the residual to avoid subtracting two large squared speeds later.
    rest = np.vstack((motion - Q @ drift, s[:, None] * Q))
    residual = np.linalg.qr(rest, mode="r")
    drift += reference * np.eye(len(wq))
    upper = np.triu_indices(len(wq))
    return PairSummary(Tq, wq, drift[upper], residual[upper])


def line(components):
    """Return power, centroid and rms width for one optically thin line.

    Supply an iterable of (PairSummary, rate) for its parents or gas regions.
    rate(T) must return finite nonnegative coefficients at temperatures in K.
    Power has units of pair weight times rate. Zero power gives two NaNs.
    """
    contributions = []
    for gas, rate in components:
        size = len(gas.weight)
        if not size:
            continue
        q = np.broadcast_to(np.asarray(rate(gas.temperature), float), (size,))
        if np.any(~np.isfinite(q) | (q < 0)):
            raise ValueError("Expected finite, nonnegative emission coefficients")
        light = gas.weight * q
        power = light.sum()
        if not np.isfinite(power):
            raise ValueError("Rescale the rates or pair weights to keep the power finite")
        if not power:
            continue
        a = np.sqrt(light / power)
        i, j = np.triu_indices(size)
        V, R = np.zeros((2, size, size))
        V[i, j] = V[j, i] = gas.drift
        R[i, j] = gas.residual
        reference = V[0, 0]
        motion = (V - reference * np.eye(size)) @ a
        mean = motion @ a
        variance = np.sum((motion - mean * a)**2) + np.sum((R @ a)**2)
        contributions.append((power, reference + mean, variance))

    if not contributions:
        return 0.0, np.nan, np.nan
    power, speed, variance = np.asarray(contributions).T
    total = power.sum()
    if not np.isfinite(total):
        raise ValueError("Rescale the rates or pair weights to keep the power finite")
    fraction = power / total
    delta = speed - speed[power.argmax()]
    center = fraction @ delta
    width = np.sqrt(fraction @ (variance + (delta - center)**2))
    return total, speed[power.argmax()] + center, width
