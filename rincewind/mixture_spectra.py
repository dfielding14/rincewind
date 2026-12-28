"""Positive quadrature for the light emitted by different wind mixtures."""

import numpy as np
from scipy.optimize import linprog

from .cloud_ratios import MixingRatios


def _moments(ratios, f, emission, tilt):
    # m is the mixture mass, x its speed in units of the slip,
    # measured from the cold donor.
    hot = np.asarray(ratios.hot)
    cold = np.asarray(ratios.cold)
    h, c = hot[:, None]*f, cold[:, None]*(1.-f)
    m = h+c
    if np.any(m == 0.):
        raise ValueError("Mixture mass underflows at a requested hot fraction")
    x = h/m
    # Heat lost from relative motion and kinetic energy left in the
    # spread of speeds sum to f(1-f). Resolve the smaller one directly.
    _, j = np.unique(f, return_index=True)
    heat = c[:, j]*x[:, j]
    dx = (hot-cold)[:, None]*(f[j]*(1.-f[j]))/m[:, j]
    drift = m[:, j]*dx**2
    energy = np.where(heat.sum(0) < drift.sum(0), heat, drift)
    energy = energy[:, energy.sum(0) > 0.]
    mechanics = np.column_stack((cold, hot, energy))

    # Each yield can have different units. Give a centroid shift of
    # 1% of the slip the same weight as a 10% error in the luminosity.
    # Include both endpoints of a moving distribution when requested.
    factors = [1.]
    if tilt is not None:
        factors += [np.exp(a-a.max())[:, None] for a in (-tilt, tilt)]
    constraints, spectra = [], []
    for w in factors:
        exact = w*mechanics
        constraints.append(exact/exact.sum(0))
        light = (m*emission)*w
        total = light.sum(0)
        light /= np.where(total > 0., total, 1.)
        centroid = (light*x).sum(0)
        spectra.extend((light, 10.*light*(x-centroid)))
    exact = np.column_stack(constraints)
    target = np.column_stack(spectra)
    reference = np.median(f[j])
    root = np.sqrt((1.-reference)*cold + reference*hot)
    # A tiny population can carry nearly all the light. Keep its
    # coefficients below 1000 in the moment constraints.
    floor = 1.e-3*np.maximum(exact.max(1), np.abs(target).max(1))
    return exact, target, np.maximum(root, floor)


def _basis(A, scale=0.):
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > 1.e-12*max(scale, s[0])]


def _select(exact, light, root, groups):
    # Unknowns multiply the original weights divided by 'root'.
    # After matching the mechanics, use the remaining constraints for
    # the largest independent variations in the light.
    Q = _basis(exact/root[:, None])
    free = groups-Q.shape[1]
    if free < 0:
        raise ValueError(f"Use at least {Q.shape[1]} groups to preserve the mechanics")
    L = light/root[:, None]
    if free:
        extra = _basis(L-Q@(Q.T@L), np.linalg.norm(L))[:, :free]
        Q, _ = np.linalg.qr(np.column_stack((Q, extra)))
    cost = np.max(np.abs(L-Q@(Q.T@L)), axis=1)
    # A simplex vertex uses at most one mixture per independent constraint.
    fit = linprog(cost, A_eq=Q.T, b_eq=Q.T@root, method="highs-ds")
    if not fit.success:
        raise ValueError("Could not reduce the mixture distribution: "+fit.message)
    i = np.flatnonzero(fit.x > 0.)
    w = np.linalg.lstsq(Q[i].T, Q.T@root, rcond=None)[0]
    keep = w > 0.
    i, w = i[keep], w[keep]/root[i[keep]]
    if (len(i) > groups or not np.allclose(w@exact[i], 1., rtol=1.e-10, atol=0.)
            or not np.allclose((w*root[i])@Q[i], root@Q, rtol=0., atol=1.e-10)):
        raise ValueError("Moments are poorly conditioned. Check the inputs or use more groups.")
    return i, w


def sample(ratios, groups, hot_fraction, emission, *, tilt=None):
    """See MixingRatios.compress_for_lines."""
    n = len(ratios.hot)
    if not isinstance(groups, (int, np.integer)) or not 1 <= groups <= n:
        raise ValueError("Choose a positive group count up to the input count")
    L = np.asarray(emission, float)
    if L.ndim == 1:
        L = L[:, None]
    if (L.ndim != 2 or L.shape[0] != n or L.shape[1] == 0
            or not np.all(np.isfinite(L) & (L >= 0.))):
        raise ValueError("Use one nonnegative finite row of emission per input mixture")
    f = np.atleast_1d(np.asarray(hot_fraction, float))
    if f.ndim != 1 or f.size not in (1, L.shape[1]) or not np.all((f > 0.) & (f < 1.)):
        raise ValueError("Use one hot fraction in (0, 1) or one per emission column")
    if groups == n:
        return ratios, np.arange(n)
    i, w = _select(*_moments(ratios, f, L, tilt), groups)
    h = w*np.asarray(ratios.hot)[i]
    c = w*np.asarray(ratios.cold)[i]
    return MixingRatios(c/c.sum(), h/h.sum()), i
