"""Change how new material is shared when the energy of the donors varies."""

from dataclasses import dataclass
from math import isfinite, log
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class _Local(NamedTuple):
    hot: jax.Array
    cold: jax.Array

    def weights(self, ndim):
        return self.hot, self.cold

    def share(self, rate, *, hot=False):
        w = self.hot if hot else self.cold
        return (w*rate).reshape((-1, rate.shape[-1]))


@dataclass(frozen=True)
class EnthalpySampling:
    """Keep mixtures with similar birth enthalpy together as a wind changes.

    sigma is the width of the lognormal hot-to-cold mass ratios.
    reference [erg/g] is the product of the mean ratio and the excess
    energy per gram of wind at the reference site. Limit the displacement
    of the sampled normal distribution to max_shift standard deviations.
    """

    sigma: float
    reference: float
    max_shift: float = .5

    def __post_init__(self):
        if not all(isfinite(x) and x > 0. for x in (self.sigma, self.reference, self.max_shift)):
            raise ValueError("Use a positive finite width, reference energy and shift limit")

    def _tilt(self, ratios):
        h, c = np.asarray(ratios.hot), np.asarray(ratios.cold)
        if min(h.min(), c.min()) < np.finfo(float).tiny:
            raise ValueError("Enthalpy sampling needs both donors in every mixture")
        tilt = (np.log(h)-np.log(c))*(self.max_shift/self.sigma)
        extent = np.ptp(tilt)-log(min(h.min(), c.min()))
        if not np.isfinite(extent) or extent > -log(np.finfo(float).tiny):
            raise ValueError("Reduce max_shift to keep donor fractions resolvable")
        return tilt

    def compress(self, ratios, groups, *, hot_fraction, emission):
        """Choose mixtures for the light at zero shift and both limits.

        Supply yields per gram at the reference site as for
        MixingRatios.compress_for_lines. Return (ratios, input_row_indices).
        """
        from ..mixture_spectra import sample
        return sample(ratios, groups, hot_fraction, emission, tilt=self._tilt(ratios))

    def _weights(self, ratios, scale, older):
        valid = jnp.where(scale > 0., scale, self.reference)
        requested = (jnp.log(valid)-log(self.reference))/self.sigma
        shift = jnp.clip(requested, -self.max_shift, self.max_shift)
        h, c = ratios.weights(scale.ndim)
        hot, cold = jnp.log(h), jnp.log(c)
        # Moving a standard normal density by d multiplies its weights
        # by exp(d*z), up to a constant common to all mixtures.
        tilt = shift*(hot-cold)/self.sigma

        def normalize(base):
            w = jax.nn.softmax(base+tilt, axis=0)
            if older:
                # New material only enters the youngest age.
                shape = (len(w)*older,) + w.shape[1:]
                w = jnp.concatenate((w, jnp.zeros(shape, dtype=w.dtype)))
            return w

        return _Local(normalize(hot), normalize(cold)), requested
