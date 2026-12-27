"""Ground-term cooling and grain heating by lines inside a static cloud."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..physics import GAMMA
from ..radiation.atoms import K_B, M_H
from . import fine, matter
from .line_transfer import X, transfer

HC = 6.62607015e-27*2.99792458e10     # erg cm
LOWER, UPPER = (0, 0, 1), (1, 2, 2)


class Emission(NamedTuple):
    levels: jax.Array      # fractions in levels 0, 1, 2
    depth: jax.Array       # line-center optical depth through a diameter
    continuum: jax.Array   # continuum depth at that line
    escaped: jax.Array     # escaping erg/s per ion in transitions 10, 20, 21
    destroyed: jax.Array   # erg/s per ion absorbed by grains
    reference: jax.Array   # original plasma power [erg/s per ion]


def _step(up, down, excess, ratio, p):
    """Newton correction for two excited levels with p0 = 1-p1-p2."""
    flow = p[..., LOWER]*up - p[..., UPPER]*down
    r1 = flow[..., 0]-flow[..., 2]
    r2 = flow[..., 1]+flow[..., 2]
    # The opacity derivative adds these positive terms to the Jacobian.
    a, b, c = jnp.moveaxis(up+excess*ratio, -1, 0)
    d, e, f = jnp.moveaxis(down+excess, -1, 0)
    det = (d+a)*(e+f)+c*e+b*(f+c+d)+a*c
    dp1 = ((e+f+b)*r1+(f-a)*r2)/det
    dp2 = ((c-b)*r1+(d+a+c)*r2)/det
    trial = jnp.maximum(0., p+jnp.stack((-dp1-dp2, dp1, dp2), axis=-1))
    return trial/trial.sum(-1, keepdims=True)


def radiation(lines, T, at, colliders, column, width, dust=0.):
    """Equilibrium in homogeneous spheres with no incoming line radiation.

    Use fine.radiation inputs and gas-phase ion diameter columns [zone, ion]
    in cm⁻². Width is total 1D rms speed including thermal motion [cm/s].
    Dust is continuum depth along a diameter [zone, ion, transition].
    """
    up, down, reference = fine.collisions(lines, T, at, colliders)
    wave = HC/jnp.where(lines.energy > 0., lines.energy, jnp.inf)
    scale = lines.A*wave**3*(column/width)[..., None]/(8.*jnp.pi*jnp.sqrt(2.*jnp.pi))

    def opacity(p):
        return scale*(lines.ratio*p[..., LOWER]-p[..., UPPER])

    def rates(p):
        depth = opacity(p)
        beta, slope, absorbed = transfer(depth, dust)
        return depth, lines.A*beta, -scale*lines.A*slope, absorbed

    def repeat(state):
        i, p, _ = state
        depth, decay, slope, _ = rates(p)
        q = _step(up, down+decay, slope*p[..., UPPER], lines.ratio, p)
        mismatch = abs(opacity(q-p))/(1.+dust+abs(depth))
        return i+1, q, jnp.maximum(jnp.max(abs(q-p)), jnp.max(mismatch))

    # A thermal guess avoids spurious inversions on opaque transitions.
    boltzmann = lines.ratio*jnp.exp(-lines.energy/(K_B*T[:, None, None]))
    start = fine.populations(boltzmann, jnp.ones_like(down))
    _, p, _ = jax.lax.while_loop(lambda q: (q[0] < 32) & (q[2] > 1.e-10),
                                 repeat, (0, start, jnp.array(1.)))
    depth, decay, _, absorbed = rates(p)
    levels = fine.populations(up, down+decay)
    valid = jnp.max(abs(levels-p), axis=-1, keepdims=True) < 1.e-7
    # Intermediate Newton trials can leave the grid. Reject invalid endpoints.
    x = opacity(levels)/(1.+dust)
    consistent = abs(x - depth/(1.+dust)) <= 1.e-7*(1.+abs(x))
    valid &= jnp.all(consistent & (x >= X[0]) & (x <= X[-1]), axis=-1, keepdims=True)
    power = levels[..., UPPER]*decay*lines.energy/(1.+absorbed)
    power = jnp.where(valid, power, jnp.nan)
    return Emission(levels, depth, jnp.broadcast_to(dust, depth.shape),
                    power, power*absorbed, reference)


def clouds(p, model, a, extra, diameter, at, number, ne):
    """Line powers per ion and ion counts weighted by the table taper."""
    net, grains = p.plasma, p.medium.grains
    lines = net.fine_structure
    T, at, collider, taper = fine.conditions(net, at, number, ne)
    dx = jnp.pad(diameter.T, ((0, 0), (1, 0))).ravel()
    dx = jnp.where(taper > 0., dx, 0.)
    m = a.mass.ravel()
    volume = m/a.density.ravel()
    width2 = model.line_width**2
    if extra.cloud_K is not None:
        K = jnp.pad(matter.flatten(extra.cloud_K), ((0, 0), (1, 0))).ravel()
        width2 += ((GAMMA-1.)*K/jnp.where(m > 0., m, 1.))[:, None]
    mass = net.atomic_weight[net.element[lines.index]]*M_H
    width = jnp.sqrt(K_B*T[:, None]/mass+width2)
    dust = 0.
    if grains is not None:
        _, state = matter.unpack(net, a.material)
        surface = dx*state.mass.sum(-1).ravel()/jnp.where(volume > 0., volume, 1.)
        dust = surface[:, None, None]*grains.ir_kappa*(.05*lines.energy/HC)**grains.ir_beta
    ions = number[:, lines.index]
    s = radiation(lines, T, at, collider, dx[:, None]*ions, width, dust)
    return s, (taper*volume)[:, None]*ions
