"""Transport and reactions of passive constituents along a steady layer."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reaction:
    """Amounts per unit mass. See docs/layer-reactions.md."""

    abundance: np.ndarray    # local amount of each state along the layer
    surface: np.ndarray      # abundances at the cold surface
    delivered: np.ndarray    # signed net delivery to the cloud per gram of wind
    transfers: np.ndarray    # total transitions from each state to every other


def _generator(q):
    """Supply the diagonal of a transition matrix from its off-diagonal rates."""
    np.fill_diagonal(q, 0.)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _propagator(generator, f):
    """Nonnegative map that preserves total abundance."""
    P = np.linalg.inv(np.eye(len(generator)) - f*generator)
    if np.any(P < -1.e-12) or not np.all(abs(P.sum(axis=1)-1.) < 1.e-6):
        raise ArithmeticError("Unresolved reactions in a steady layer")
    P = np.maximum(P, 0.)
    return P/P.sum(axis=1, keepdims=True)


def react(layer, wind, cloud, rates, *, recycling=np.inf):
    """Mix and react one set of states on a prescribed steady profile.

    Supply donor amounts per unit mass and nonnegative inverse times
    rates[y, source, target], with zero diagonal. The cloud sends
    'recycling' units of mass through the surface for every unit taken
    from the wind. Infinity fixes the surface composition. Zero lets
    the processed wind leave freely. Temperature, electron density
    and any other inputs to the rates stay fixed.
    """
    wind, cloud = np.asarray(wind, float), np.asarray(cloud, float)
    y, mass = np.asarray(layer.fraction), np.asarray(layer.mass)
    if wind.ndim != 1 or cloud.shape != wind.shape or not wind.size:
        raise ValueError("Supply each state in both the wind and the cloud")
    if y.ndim != 1 or mass.shape != y.shape or not y.size:
        raise ValueError("Supply a time weight at each wind fraction")
    if not (y[0] >= 0. and y[-1] <= 1.) or np.any(np.diff(y) < 0.):
        raise ValueError("Wind fraction must increase from cloud to wind")
    if not recycling >= 0. or np.any((y == 1.) & (mass != 0.)):
        raise ValueError("Need nonnegative recycling and zero mass at the wind edge")
    q = np.broadcast_to(np.asarray(rates, float), (len(y), len(wind), len(wind)))
    if any(np.any(~np.isfinite(x) | (x < 0.)) for x in (wind, cloud, y, mass, q)):
        raise ValueError("Amounts and transition rates must be finite and nonnegative")
    if np.any(q.diagonal(axis1=-2, axis2=-1)):
        raise ValueError("Leave the diagonal of the transition rates zero")

    # At any point the incoming flux has the form F = b + X A.
    # A is a transition generator and b sums to the incident abundance.
    A = np.zeros(q.shape[1:])
    b = wind
    steps = []
    for i in reversed(range(len(y))):
        A = _generator(A + mass[i]*q[i])
        previous = y[i-1] if i else 0.
        if previous == y[i]:
            steps.append(None)
            continue
        f = (y[i]-previous)/(1.-previous)
        w = (1.-y[i])/(1.-previous)
        P = _propagator(A, f)
        b = b @ P
        steps.append((w*P, f*b))
        # A P = (P-I)/f. Obtain the diagonal from conservation to
        # avoid subtracting almost equal numbers for close neighbors.
        A = _generator(P) * (w/f)

    if np.isinf(recycling):
        surface = cloud
    else:
        v = 1./(1.+recycling)
        surface = (v*b + (recycling*v)*cloud) @ _propagator(A, v)
    # Use the better-conditioned expression if the surface exchanges
    # little fresh material but a great many charge transitions occur.
    if recycling <= -np.trace(A):
        delivered = surface + recycling*(surface-cloud)
    else:
        delivered = b + surface @ A
    abundance = np.empty((len(y), len(wind)))
    x = surface
    for i, step in enumerate(reversed(steps)):
        if step is not None:
            matrix, contribution = step
            x = x @ matrix + contribution
        abundance[i] = x
    transfers = np.einsum("a,ai,aij->ij", mass, abundance, q)
    return Reaction(abundance, surface, delivered, transfers)
