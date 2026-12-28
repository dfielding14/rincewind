"""Follow groups of material stripped during successive time intervals."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import jax.numpy as jnp

from .. import cloud_internal
from ..physics import GAMMA
from . import buoyancy, matter, occupied


@dataclass(frozen=True)
class BirthIntervals:
    """Keep the last 'count' intervals separate, then pool older material.

    The intervals have duration 'width' in seconds. Boundaries are at
    origin + k*width, for every integer k. A state at a boundary has
    already moved to the new interval.
    """

    count: int
    width: float
    origin: float = 0.

    def __post_init__(self):
        if not isinstance(self.count, Integral) or self.count < 1:
            raise ValueError("Use a positive integer number of birth intervals")
        if not (isfinite(self.width) and self.width > 0. and isfinite(self.origin)):
            raise ValueError("Birth intervals need a positive duration and a finite origin")
        object.__setattr__(self, "count", int(self.count))
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "origin", float(self.origin))

    def _roundoff(self, t):
        return 8.*jnp.finfo(float).eps*jnp.maximum(abs(t), abs(self.origin))

    def _index(self, t):
        return jnp.floor(((t-self.origin)+self._roundoff(t))/self.width)

    def _end(self, time, stop):
        event = self.origin+(self._index(time)+1.)*self.width
        # Coincident source, output and cohort times can differ by an ulp.
        return jnp.where(event < stop-self._roundoff(stop), event, stop)


def shift(g, model, state):
    """Move whole cohorts. Only the final two exchange heat or momentum."""
    from . import medium, multifluid, stripped

    old = state.medium
    law, layers = model.stripped, model.layers
    n = law.groups.parents(len(old.cold))
    w = n*len(law.ratios.hot)
    young, left, right = slice(n, n+w), slice(-2*w, -w), slice(-w, None)

    def move(x, *, incident=False):
        if x is None:
            return None
        if incident:
            # The last photon field is an initial guess for the next solve.
            # Its values are intensities, not inventories.
            m = old.cold[..., 0, None, None]
            f = m[left]/stripped._safe(m[left]+m[right])
            first, last = x[young], f*x[left]+(1.-f)*x[right]
        else:
            first, last = jnp.zeros_like(x[young]), x[left]+x[right]
        return jnp.concatenate((x[:n], first, x[n:-2*w], last))

    flux = move(matter.streams(old.flux, layers), incident=True)
    raw = old._replace(cold=move(old.cold), cloud_K=move(old.cloud_K),
                       cloud_V=move(old.cloud_V), flux=matter.flatten(flux))
    if old.h2_rate is not None:
        rates = move(matter.streams(old.h2_rate[:, 1:], layers))
        h2 = jnp.concatenate((old.h2_rate[:, :1], matter.flatten(rates)), axis=1)
        raw = raw._replace(h2_rate=h2)

    # The old streams carried this energy in their relative motion.
    # Their summed total energy already includes it. Credit only the layers.
    loss = stripped._joined(old.cold[left], old.cold[right])
    dh = loss if raw.cloud_V is None else GAMMA*loss
    tail = raw.cold[right, :, 5:]
    record = matter.layers(tail, layers)
    H = record[..., -1]
    record = record.at[..., -1].add(dh[..., None]*jnp.asarray(layers))
    extra = raw._replace(cold=raw.cold.at[right, :, 5:].set(record.reshape(tail.shape)))
    U = state.U
    if model.displacement:
        # Include the expansion as the last cohort heats at common pressure.
        P = buoyancy.pressure(g, occupied.full(g, U, old.cold, True))
        U, extra = multifluid.compress(g, U, extra, P, model, initial=raw)
    elif raw.cloud_V is None and raw.cloud_K is not None:
        # Heating at fixed pressure expands the old cloud material.
        # Let its random motions do adiabatic work during expansion.
        K = cloud_internal.compressed(raw.cloud_K[right], H, record[..., -1])
        extra = medium.record(extra, internal_work=K-raw.cloud_K[right])
        extra = extra._replace(cloud_K=raw.cloud_K.at[right].set(K))
    if raw.cloud_V is None:
        a = matter.phases(g, U, state.ions, extra, layers, model.displacement)
        volume = (a.mass[:, 1:]/a.density[:, 1:]).sum(1)
        peak = jnp.maximum(extra.peak_filling, jnp.max(volume/g.volume))
        extra = extra._replace(peak_filling=peak)
    return state._replace(U=U, medium=extra)
