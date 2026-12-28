"""Passage of fast ions through a uniform cloud layer. All inputs are cgs.

The final two axes are (outcome, initial charge). Leading axes broadcast.
Column densities of charged targets have a last axis for electrons, H+,
and the sum He+ + 4 He++. See docs/ion-slowing.md for the approximations.
"""

from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.special import erf, i0e, i1e
import numpy as np

from ..radiation.atoms import EV, K_B, M_H
from . import cx_beam, interface_cx

M_E = 9.1093837e-28             # g
M_U = 1.6605391e-24             # g per atomic mass unit
E2 = 2.3070776e-19              # e² in erg cm


class Passage(NamedTuple):
    returned: object       # probability per terminal charge, rejoining the wind
    deposited: object      # probability per terminal charge, joining the cloud
    momentum: object       # returned probability times exit/entry speed
    energy: object         # returned probability times squared speed ratio
    captures: object       # net donor counts by parent charge
    light: object          # total cascade energy [erg], then photons by line
    light_first: object    # light times emission/entry speed
    light_second: object   # light times squared emission/entry speed


def _gauss(nodes):
    """Gauss-Legendre rule on the unit interval."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    return .5*(1.+x), .5*w


class Range(NamedTuple):
    step: object
    slope: object
    cost: object

    @property
    def total(self):
        return self.cost[..., -1:]

    def ratio(self, cost):
        """Speed remaining after this much integrated charge squared."""
        # Interpolate the range derivative linearly on each interval.
        # Invert its integral with the cancellation-free quadratic root.
        i = jnp.sum(cost[..., None] > self.cost[..., None, 1:-1], axis=-1)

        def take(array, offset=0):
            return jnp.take_along_axis(array, i+offset, axis=-1)

        a, b = take(self.slope), take(self.slope, 1)
        d = jnp.maximum(0., cost-take(self.cost))
        root = jnp.sqrt(jnp.maximum(0., a*a+2.*(b-a)*d))
        f = jnp.minimum(1., 2.*d/jnp.where(a > 0., a+root, 1.))
        return jnp.maximum(0., 1.-self.step*(i+f))


def coulomb(mass, speed, T, charged, log=20., grid=12):
    """Construct a charge-independent Coulomb range in a Maxwellian gas.

    With s the fraction of the layer traversed, cost = integral q² ds.
    The ion thermalizes at range.total, three cloud thermal dispersions.
    A zero charged column or Coulomb logarithm disables stopping.
    """
    if grid < 1:
        raise ValueError("The Coulomb range needs at least one speed interval")
    speed, T, ne, hp, he = jnp.broadcast_arrays(
        speed, T, *jnp.moveaxis(jnp.asarray(charged), -1, 0))
    active = ((ne+hp+he) > 0.) & (log > 0.)
    cut = 3.*jnp.sqrt(K_B*T/mass)/jnp.maximum(1., speed)
    step = ((1.-jnp.minimum(1., cut))/grid)[..., None]
    ratio = 1.-jnp.arange(grid+1)*step
    v = speed[..., None]*ratio
    targets = jnp.array([M_E, M_H, 4.*M_H])
    x = v[..., None]*jnp.sqrt(targets/(2.*K_B*jnp.maximum(1., T[..., None, None])))
    psi = erf(x)-2./jnp.sqrt(jnp.pi)*x*jnp.exp(-x*x)
    columns = jnp.stack((ne, hp, he), -1)
    weighted = columns*(1./targets+1./mass)
    drag = 16.*jnp.pi*log*E2**2/mass*jnp.sum(psi*weighted[..., None, :], -1)
    slope = 4.*step*speed[..., None]**4*ratio**3/jnp.maximum(drag, 1.)
    slope = jnp.where(active[..., None], slope, 1.e30)
    increment = .5*(slope[..., 1:]+slope[..., :-1])
    cost = jnp.concatenate((jnp.zeros_like(step), jnp.cumsum(increment, axis=-1)), -1)
    return Range(step, slope, cost)


def ion(mass, charge, speed, T, charged, *, log=20., grid=12):
    """Frozen charge. Returns the speed ratio or zero for thermal deposition."""
    speed, charge = jnp.broadcast_arrays(speed, charge)
    path = coulomb(mass, speed, T, charged, log, grid)
    spent = jnp.broadcast_to(charge[..., None]**2, path.total.shape)
    u = jnp.where(spent < path.total, path.ratio(spent), 0.)
    return jnp.where(charge == 0, 1., u[..., 0])


def critical_speed(mass, charge, T, charged, *, log=20., grid=12):
    """Entry speed [cm/s] just sufficient to cross at fixed charge.

    Use this to split a velocity integral at the abrupt thermal cutoff.
    Captures lower the threshold for projectiles that reduce their charge.
    A neutral projectile or an inactive Coulomb path has no threshold.
    """
    # The cold-plasma bound sets all Maxwell factors to one. Integrate
    # down from that upper speed and find where charge² of range remains.
    targets = jnp.array([M_E, M_H, 4.*M_H])
    weighted = jnp.sum(jnp.asarray(charged)*(1./targets+1./mass), axis=-1)
    q2 = jnp.asarray(charge)**2
    drag = 16.*jnp.pi*log*E2**2/mass*weighted*q2
    cut = 3.*jnp.sqrt(K_B*T/mass)
    upper = (cut**4+drag)**.25
    path = coulomb(mass, upper, T, charged, log, grid)
    cost = jnp.maximum(0., path.total-q2[..., None])
    speed = upper*path.ratio(cost)[..., 0]

    # The speed grid of an entering ion starts at its own speed. Two
    # Newton corrections align the estimate with that grid's range.
    for _ in range(2):
        path = coulomb(mass, speed, T, charged, log, grid)
        derivative = path.slope[..., 0]
        error = q2-path.total[..., 0]
        correction = error*speed*path.step[..., 0]/jnp.where(derivative > 0., derivative, 1.)
        speed = jnp.clip(speed+correction, cut, upper)
    return jnp.where(drag > 0., speed, 0.)


def _captures(tau, nodes):
    """Capture positions and weights for an exponentially attenuated beam."""
    # Integrate in y = 1 - exp(-depth/3). The density is proportional
    # to (1-y)². This resolves early captures even in a thick layer.
    x, w = _gauss(nodes)
    y = -jnp.expm1(-tau[..., None]/3.)*x
    position = -3.*jnp.log1p(-y)/jnp.where(tau > 0., tau, 1.)[..., None]
    weight = w*(1.-y)**2
    return position, weight/weight.sum(-1, keepdims=True)


def _mean_capture(tau):
    """Mean fractional position conditional on capture at fixed cross section."""
    t = jnp.maximum(tau, .001)
    return jnp.where(tau < .001, .5-tau/12., 1./t+jnp.exp(-t)/jnp.expm1(-t))


def _ancestors(values, i, nodes):
    """Group the branches ending at charge i+5 by their starting charge."""
    sums = [jnp.zeros_like(values[..., 0])]*i
    start = 0
    for power in range(4-i):
        end = start+nodes**power
        sums.append(values[..., start:end].sum(axis=-1))
        start = end
    return jnp.stack(sums, -1)


def oxygen(table, speed, T, neutral, charged, *, survival=1., log=20., nodes=2, grid=12):
    """Follow O⁵⁺ through O⁸⁺ until exit or thermalization.

    Each capture reduces the Coulomb cost per unit column. Cross sections
    and yields are sampled at the estimated mean capture speed of each
    branch. Charge 5 continues to slow without further captures. Of the
    mobile nuclei that captured, a fraction survival rejoins the wind.
    """
    speed, neutral, T, _ = jnp.broadcast_arrays(speed, neutral, T, jnp.asarray(charged)[..., 0])
    path = coulomb(table.mass, speed, T, charged, log, grid)
    enter = interface_cx.interpolate(table, jnp.maximum(speed, 1.))[..., 0]
    one = jnp.ones_like(path.total)
    empty = one[..., :0]
    spent, left, beam = empty, empty, empty
    rows = []
    light = 0.
    for i in (3, 2, 1, 0):
        # Add a new incident charge ahead of the daughters from higher q.
        spent = jnp.concatenate((one*0., spent), -1)
        left = jnp.concatenate((one, left), -1)
        beam = jnp.concatenate((one, beam), -1)
        q2 = (i+5)**2
        end = spent+q2*left
        available = jnp.minimum(left, jnp.maximum(0., (path.total-spent)/q2))
        if i:
            donors = neutral[..., None]*available
            first = donors*enter[..., i-1, None]
            where = spent+q2*available*_mean_capture(first)
            ratio = path.ratio(where)
            v = speed[..., None]*ratio
            data = interface_cx.interpolate(table, jnp.maximum(v, 1.))[..., i-1, :]
            sigma = data[..., 0]
            tau = donors*sigma
            capture = -beam*jnp.expm1(-tau)
            count = capture/jnp.where(sigma > 0., sigma, 1.)
            emission = count[..., None]*data[..., 1:]
            mid = ratio[..., None]
            moments = jnp.stack((emission, emission*mid, emission*mid*mid))
            light += _ancestors(jnp.swapaxes(moments, -1, -2), i, nodes)
            exit_beam = beam*jnp.exp(-tau)
        else:
            exit_beam = beam

        keep = jnp.where(jnp.arange(end.shape[-1]) == 0, 1., survival)
        returned = jnp.where(end < path.total, keep*exit_beam, 0.)
        u = path.ratio(end)
        row = jnp.stack((returned, exit_beam-returned, returned*u, returned*u*u), -2)
        rows.append(_ancestors(row, i, nodes))
        if i:
            position, weight = _captures(tau, nodes)
            distance = available[..., None]*position
            shape = (*distance.shape[:-2], -1)
            spent = (spent[..., None]+q2*distance).reshape(shape)
            left = (left[..., None]-distance).reshape(shape)
            beam = (capture[..., None]*weight).reshape(shape)

    returned, deposited, momentum, energy = jnp.moveaxis(jnp.stack(rows[::-1], -2), -3, 0)
    events = cx_beam.captures(returned+deposited)
    return Passage(returned, deposited, momentum, energy, events, *light)


def hydrogen_cross(speed):
    """Resonant proton–H exchange [cm²], Janev & Smith (1993), §2.3.1."""
    e = jnp.clip(.5*M_U*speed**2/(1.e3*EV), 1.2e-4, 1.e4)
    return 3.2345e-16*jnp.log(235.88/e+2.3713)/(
        1.+.038371*e+3.8068e-6*e**3.5+1.1832e-10*e**5.4)


def _occupation(a, b, stop, nodes):
    """Distribution of charged path length after at least one swap.

    a and b are the forward and reverse optical depths. Separate rays
    that leave as neutral and charged. Split the quadrature at stopping.
    The atom of probability exp(-a) at unit length is handled separately.
    """
    t = jnp.maximum(a+b, 1.e-100)
    neutral = -a/t*jnp.expm1(-t)
    reversed_ = jnp.maximum(0., -jnp.expm1(-a)-neutral)
    # Exclude remote tails at very large exchange depth.
    center = b/t
    width = 8.*jnp.sqrt(center*(1.-center)/t)+16./t
    lo, hi = jnp.maximum(0., center-width), jnp.minimum(1., center+width)
    split = jnp.clip(stop, lo, hi)
    x, w = _gauss(nodes)
    c = jnp.concatenate((lo+(split-lo)*x, split+(hi-split)*x), -1)
    weight = jnp.concatenate(((split-lo)*w, (hi-split)*w), -1)

    # Summing the even and odd numbers of exchanges gives modified
    # Bessel functions. Scaled forms avoid overflow at large depth.
    u, v = jnp.sqrt(a*c), jnp.sqrt(b*(1.-c))
    z = 2.*u*v
    base = weight*jnp.exp(-(u-v)**2)
    odd = base*i0e(z)
    even = base*c*jnp.where(z > 0., 2.*i1e(z)/jnp.maximum(z, 1.e-100), 1.)
    odd *= neutral/jnp.maximum(odd.sum(-1, keepdims=True), 1.e-100)
    even *= reversed_/jnp.maximum(even.sum(-1, keepdims=True), 1.e-100)
    return c, odd, even


def proton(speed, T, neutral, charged, *, survival=1., log=20., nodes=2, grid=12):
    """Protons exchange with H I and the fast neutrals can exchange back.

    Use the same entrance-speed cross section in both directions.
    A fast neutral coasts, and an ion reaching thermal speed stops as H+.
    The surviving fraction applies after *any* swap, including reversals.
    Initial charge is 1, terminal charges are 0 and 1. The net donors
    count terminal neutrals. Resonant exchange here emits no photons.
    """
    charged = jnp.asarray(charged)
    speed, neutral, hp, T = jnp.broadcast_arrays(speed, neutral, charged[..., 1], T)
    path = coulomb(M_H, speed, T, charged, log, grid)
    cross = hydrogen_cross(speed)[..., None]
    a, b = neutral[..., None]*cross, hp[..., None]*cross
    cost, odd, even = _occupation(a, b, path.total, nodes)
    intact = jnp.exp(-a)
    bare = jnp.ones_like(intact)
    cost = jnp.concatenate((cost, bare), -1)
    odd = jnp.concatenate((odd, bare*0.), -1)
    even = jnp.concatenate((even, intact), -1)
    mobile = cost < path.total
    final0 = jnp.where(mobile, odd, 0.)
    final1 = jnp.where(mobile, even, even+odd)
    terminal = jnp.stack((final0, final1), -2)
    keep = jnp.where(jnp.arange(cost.shape[-1]) == cost.shape[-1]-1, 1., survival)
    returned = terminal*(keep*mobile)[..., None, :]
    ratio = path.ratio(cost)[..., None, :]

    def total(x):
        return x.sum(axis=-1, keepdims=True)

    light = total(terminal[..., :0, :])
    return Passage(total(returned), total(terminal-returned), total(returned*ratio),
                   total(returned*ratio**2), total(terminal[..., :1, :]),
                   light, light, light)
