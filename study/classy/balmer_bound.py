"""A wind luminosity floor allowing arbitrary narrow Gaussian mixtures."""
import numpy as np
from scipy.special import betainc

from .balmer import Balmer, L_UNIT
from .balmer_data import BASE, EDGES, RATIO, SHIFT


def contrast(width_max=72.0, start=150.0):
    """Weight the paired wings and subtract an upper bound on core leakage."""
    (j,) = np.flatnonzero(EDGES[:-1] == start)
    if j <= 2:
        raise ValueError("The wing must lie above the 70–110 km/s band")
    w = np.zeros(len(EDGES) - 1)
    w[j] = EDGES[j + 1] / (EDGES[j + 1] - EDGES[j])
    w[j + 1 :] = 1.0
    g = Balmer.narrow(width_max)
    w[2] = -(w @ g) / g[2]
    return w


def response_limit(w, baseline):
    """Largest positive response to any symmetric unimodal line of unit area."""
    bounds = np.unique(np.r_[EDGES, SHIFT - EDGES, SHIFT + EDGES, BASE])
    v = (bounds[1:] + bounds[:-1]) / 2

    def value(speed):
        return np.r_[w, 0.0][np.searchsorted(EDGES[1:], np.abs(speed))]

    # Include all three sets of remote windows in the measurement.
    kernel = value(v) - 0.5 * (RATIO + 1 / RATIO) * value(v - SHIFT)
    kernel += (w @ baseline) * (v >= BASE[0])
    # A decreasing nonnegative density is a mixture of uniform intervals.
    cumulative = np.cumsum(np.maximum(kernel, 0.0) * np.diff(bounds))
    return np.max(cumulative / bounds[1:])


def maximum_slit(seeing=0.992, beta=2.88):
    """Throughput of a centered point source through an infinitely long slit."""
    a2 = (seeing / 2) ** 2 / np.expm1(np.log(2) / beta)
    return betainc(0.5, beta - 1, 0.45**2 / (a2 + 0.45**2))


if __name__ == "__main__":
    h = Balmer([0.27, 2.7])
    print("Largest core width, wing onset, contrast, error, luminosity floor, relaxed floor")
    for s, a in [(57.3, 150.0), (72.0, 150.0), (90.0, 190.0), (110.0, 240.0)]:
        w = contrast(s, a)
        f = w @ h.flux
        error = np.sqrt(w @ h.cov @ w)
        scale = L_UNIT / response_limit(w, h.base)
        floor = scale * f / maximum_slit()
        relaxed = scale * (f - 2 * error) / (1.2 * maximum_slit(0.83))
        print(f"{s:5.1f} {a:5.0f} {f:7.3f} {error:7.3f} {floor:.4g} {relaxed:.4g}")
