"""Statistical equilibrium and conservative line exchange within one cloud."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .fine import populations
from .shell_transfer import transfer
from .trapping import HC, LOWER, UPPER, X


class Result(NamedTuple):
    levels: jax.Array
    depth: jax.Array
    escaped: jax.Array    # by emitting shell
    destroyed: jax.Array  # by receiving shell
    cooling: jax.Array    # signed net radiation at each shell


def _linear(f, y):
    """Solve the linearized equilibrium system for implicit derivatives."""
    return jnp.linalg.solve(jax.vmap(f)(jnp.eye(y.size)).T, y)


def _weak_gain(area, depth, dust):
    """Bound the gain along any chord. Clip only the iterates of the solver."""
    gain = jnp.maximum(0., X[0]*dust - depth)
    # An annulus of relative area a spans at most sqrt(a) diameters.
    # Packing all gain at its peak next to a tangent gives the upper bound.
    bound2 = gain.max(0) * (area @ gain)
    weak = bound2 <= X[0]**2
    factor = -X[0]/jnp.sqrt(jnp.maximum(X[0]**2, bound2))
    safe = jnp.where(weak | (gain == 0.), depth, X[0]*dust - factor*gain)
    return safe, jnp.all(weak)


def _broyden(f, x):
    """Accelerate iteration of x - f(x) using secants of the inverse Jacobian."""
    eye = jnp.eye(len(x))

    def step(state):
        i, p, r, B, _ = state
        dp = -B @ r
        trial = (p+dp).reshape(-1, 2)
        bad = jnp.any(trial < 0.) | jnp.any(trial.sum(-1) > 1.)
        dp, B = jnp.where(bad, -r, dp), jnp.where(bad, eye, B)
        q = p+dp
        s = f(q)
        dr, row = s-r, dp @ B
        den = row @ dr
        B += (dp - B @ dr)[:, None]*row/jnp.where(abs(den) > 1.e-55, den, 1.)
        return i+1, q, s, B, jnp.max(abs(s)/(1.e-25+abs(q)))

    state = (0, x, f(x), eye, jnp.array(1.))
    _, p, r, _, err = jax.lax.while_loop(lambda s: (s[0] < 48) & (s[-1] > 1.e-12), step, state)
    return jnp.where(err < 1.e-9, p-r, jnp.nan)


def solve(grid, A, energy, ratio, up, down, column, width, dust, order=16):
    """Solve one ion with transitions 10, 20, 21 and no incident radiation.

    Supply per-transition A [1/s], energy [erg] and upper/lower weight ratio.
    The collisional rates up and down [1/s] and grain depths dust have axes
    [layer, transition]. Give each layer's ion column [cm⁻²] and rms width
    [cm/s]. Compute both column and dust over the full cloud diameter using
    that layer's properties.
    Multiply powers [erg/cm²/s] by total cloud volume / diameter. Summed over
    transitions, cooling equals local collisional energy loss, which can be negative.
    Nonconvergence or a large upper bound on gain along a chord gives NaN powers.
    """
    wave = HC/jnp.where(energy > 0., energy, jnp.inf)
    scale = (column/width)[:, None]*A*wave**3/(8*jnp.pi*jnp.sqrt(2*jnp.pi))
    area = grid.area.reshape(len(column), -1).sum(1)

    def rates(x, local):
        q = x.reshape(-1, 2)
        p = jnp.concatenate((1.-q.sum(-1, keepdims=True), q), axis=1)
        lower, upper = p[:, LOWER], p[:, UPPER]
        contrast = ratio*lower-upper
        depth = scale*contrast
        safe, weak = _weak_gain(area, depth, dust)
        beta, grain, pair = transfer(grid, safe, dust, width, order, local=local)
        return p, upper, contrast, depth, beta, grain, pair*scale[None, :], weak

    def balance(x):
        _, upper, _, _, loss, _, pair, _ = rates(x, True)
        # Keep photons absorbed again in the same layer out of the decay
        # rate. Photons from other layers induce upward and downward rates.
        pump = A*(pair*upper[None, :]).sum(1)
        p = populations(up+ratio*pump, down+A*loss+pump)
        return x-p[:, 1:].ravel()

    start = populations(up, down+A)
    x = jax.lax.custom_root(balance, start[:, 1:].ravel(), _broyden, _linear)
    p, upper, contrast, depth, beta, grain, pair, weak = rates(x, False)
    # Count line exchange with opposite signs for the two participating shells.
    flow = upper[:, None]*contrast[None, :]-contrast[:, None]*upper[None, :]
    net = upper*(beta+grain.sum(1)) + (pair*flow).sum(1)
    power = (column*grid.fraction)[:, None]*(energy*A)
    power = jnp.where(weak, power, jnp.nan)
    emitted = power*upper
    return Result(p, depth, emitted*beta, (emitted[:, None]*grain).sum(0), power*net)
