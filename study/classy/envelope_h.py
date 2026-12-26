"""Compare cold-fragment columns with Xu, Fielding et al. (2026), Table 1.

The published estimates come from the UV absorption lines. Do not add this
likelihood to a likelihood for those same photons.

Given a JointFit instance and one launch vector, use

    cold, warm, uv, nh = fit.inputs(x)
    h = Hydrogen(fit.uv)
    peak, width, log_column = h.summaries(*uv, diameter_NH=nh)
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr

from .envelope import HOST
from .fit import Likelihood
from .steady import load_hosts


class Hydrogen:
    """Mean column against the stellar image used in a Silicon projection.

    Use positive speeds for blueshifts in the COS frame. Each shell and ray
    contributes a Gaussian centered on its projected speed. The Doppler
    width is that of the UV tracer. Smoothing the column by the COS width
    approximates finite resolution. It does not model the observers' line
    decomposition or ionization correction. Use sigma_inst=0 to omit it.
    """

    def __init__(self, silicon, *, sigma_inst=None):
        self.si = silicon
        self.sigma = silicon.sigma if sigma_inst is None else sigma_inst
        if not np.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("Expected a nonnegative instrumental dispersion")
        self.data = Likelihood(load_hosts()[HOST], predict=None)

    def components(
        self,
        v_kms,
        group_hits,
        cloud_hits,
        diameter_NSiII,
        ne_cm3,
        b_kms,
        bulk_kms,
        internal_kms=0.0,
        *,
        diameter_NH
    ):
        """Return speed, dispersion and integrated column of each Gaussian.

        The mean chord is 2/3 of the diameter at both surfaces. Cloud
        columns add linearly even if individual silicon lines saturate.
        To test conversion at one reference abundance, multiply diameter_NH
        by the local abundance divided by the reference abundance.
        """
        si = self.si
        u, h, k, _, _, b, s, t = si.shells(
            v_kms, group_hits, cloud_hits, diameter_NSiII, ne_cm3, b_kms, bulk_kms, internal_kms
        ).T
        nh = np.broadcast_to(diameter_NH, u.shape)
        if np.any(nh < 0.0) or not np.isfinite(nh).all():
            raise ValueError("Invalid hydrogen column")
        column = si.weight[:, None] * si.path * ((4 / 9) * h * k * nh)
        mean = si.mu * u - si.vsys
        # If enabled, match the variance of the uniform velocity gradient.
        sigma = np.sqrt(s * s + t * t + b * b / 2 + self.sigma**2 + si.interval(u) ** 2 / 12)
        use = column > 0.0
        return mean[use], sigma[use], column[use]

    def summaries(self, *uv, diameter_NH):
        """Peak blueshift, fast-side HWHM (km/s), log10 blue column (cm⁻²)."""
        mean, sigma, column = self.components(*uv, diameter_NH=diameter_NH)
        blue = column @ ndtr(mean / sigma)
        if blue <= 0.0:
            return np.full(3, np.nan)
        amplitude = column / sigma

        def profile(speed):
            z = (speed - mean) / sigma
            return amplitude @ np.exp(-0.5 * z * z)

        # Resolve even the narrowest component. Beyond the largest mean
        # plus two dispersions the mixture is below half its maximum.
        step = sigma.min() / 3
        end = max(0.0, mean.max()) + 2 * sigma.max()
        grid = np.arange(0.0, end + step, step)
        y = np.array([profile(x) for x in grid])
        peaks = np.flatnonzero((y[:-1] >= np.r_[0.0, y[:-2]]) & (y[:-1] > y[1:]))
        peak, height = 0.0, y[0]
        for i in peaks:
            bounds = (grid[max(0, i - 1)], grid[i + 1])
            opt = minimize_scalar(lambda x: -profile(x), bounds=bounds, method="bounded")
            if -opt.fun > height:
                peak, height = opt.x, -opt.fun
        # Find the first crossing. A dip between distinct peaks may cross
        # the threshold twice between two grid points, so refine each trough.
        right = grid[np.flatnonzero((grid > peak) & (y < height / 2))[0]]
        dips = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:])) + 1
        for i in dips:
            if peak < grid[i] < right:
                opt = minimize_scalar(profile, bounds=(grid[i - 1], grid[i + 1]), method="bounded")
                if opt.fun < height / 2:
                    right = opt.x
                    break
        half = brentq(lambda x: profile(x) - height / 2, peak, right)
        return np.array([peak, half - peak, np.log10(blue)])

    def loglike(self, summary):
        """Relative log likelihood with independent asymmetric table errors."""
        return self.data.relative_logp(np.asarray(summary)[None, :])[0]
