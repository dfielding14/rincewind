"""Delayed energy transfer within each source of diffuse turbulence.

The last axis carries three nonnegative energy fractions. Their model
lengths are (3/2, 1, 1/2) times a common size S. KL stores the usual
energy and its first length moment, so a change in the partition alone
can change the integral length. U already includes this energy.
"""

import jax
import jax.numpy as jnp


def _ratio(a, b):
    return a/jnp.where(b > 0., b, 1.)


def _moment(f):
    return 1.5*f[..., 0]+f[..., 1]+.5*f[..., 2]


def developed(KL):
    """Equal energies at steady driving, zero fractions in quiet gas."""
    return (KL[:, ::2, None] > 0.)*jnp.full(3, 1./3.)


def deposit(f, KL, added, source):
    """Put surviving new energy in stage 1 of the selected population."""
    K = KL[:, ::2]
    share = jnp.clip(_ratio(added, K[:, source]), 0., 1.)
    share = jnp.where(f[:, source].sum(-1) > 0., share, 1.)
    old = f[:, source]*(1.-share[:, None])
    f = f.at[:, source].set(old.at[:, 0].add(share))
    return jnp.where(K[..., None] > 0., f, 0.)


def fields(model, mass, KL, f):
    """Stage energies [erg/g], sizes [cm] and forward rates [erg/g/s]."""
    K = KL[:, ::2]
    k = (K/mass[:, None])[..., None]*f
    S = _ratio(KL[:, 1::2], K*_moment(f))
    v = jnp.sqrt(2.*k)
    next_v = jnp.stack((v[..., 1], v[..., 2], v[..., 2]), axis=-1)
    rates = _ratio(3.**1.5*model.decay*2.*k*next_v, S[..., None])
    return k, S[..., None]*jnp.array([1.5, 1., .5]), rates


def _pair(a, b, clock):
    """Exact velocity exchange du/dt=-u v, dv/dt=u² for a=u², b=v²."""
    x = jnp.tanh(clock*jnp.sqrt(a+b))
    r = jnp.sqrt(_ratio(b, a+b))
    denom = (1.+r*x)**2
    left = a*(1.-x)*(1.+x)/denom
    moved = a*x*(2.*r+(1.+r*r)*x)/denom
    return left, b+moved


def _loss(c, clock):
    x = clock*jnp.sqrt(c)
    t = 1./(1.+x)
    return c*t*t, c*(x*t)*(1.+t)


def _growth(f):
    """Dilate only for excess tail energy, saturating at self-similar decay."""
    f = _ratio(f, f.sum(-1, keepdims=True))
    late = (5.**.5-1.)/2.
    excess = jnp.clip((f[..., 2]-1./3.)/(late-1./3.), 0., 1.)
    return _ratio(excess**2, _moment(f))


def decay(model, mass, KL, f, dt):
    """Return KL, stage fractions and heat [erg] from local cascade evolution.

    At fixed S the adjacent pairs and terminal loss each integrate exactly.
    Split them symmetrically and limit each population's transfer clock
    per substep to 0.2. The gas step remains unchanged.
    """
    if model.decay == model.growth == 0.:
        return KL, f, jnp.zeros_like(mass)
    K = KL[:, ::2]
    S = _ratio(KL[:, 1::2], K*_moment(f))
    travel = dt*jnp.sqrt(2.*K/mass[:, None])
    rate = 3.**1.5*model.decay

    def advance(state):
        left, size, f, heat = state
        # Measure energies in initial K and time as distance at initial rms speed.
        speed = jnp.sqrt(f.sum(-1))
        step = left
        if rate:
            limit = .2*_ratio(size, rate*speed)
            step = jnp.where((limit > 0.) & (speed > 0.), jnp.minimum(left, limit), left)
        if model.growth:
            size += .5*model.growth*step*speed*_growth(f)
        clock = rate*_ratio(step, size)
        a, b, c = f[..., 0], f[..., 1], f[..., 2]
        c, first = _loss(c, .5*clock)
        b, c = _pair(b, c, .5*clock)
        a, b = _pair(a, b, clock)
        b, c = _pair(b, c, .5*clock)
        c, last = _loss(c, .5*clock)
        new = jnp.stack((a, b, c), axis=-1)
        if model.growth:
            size += .5*model.growth*step*jnp.sqrt(new.sum(-1))*_growth(new)
        return left-step, size, new, heat+first+last

    start = travel, S, f, jnp.zeros_like(K)
    _, S, new, loss = jax.lax.while_loop(lambda x: jnp.any(x[0] > 0.), advance, start)
    kept = new.sum(-1)
    f = _ratio(new, kept[..., None])
    # Compute the smaller inventory directly, then take its complement.
    lost = K*loss
    left = jnp.where(kept > .5, K-lost, K*kept)
    heat = jnp.where(kept > .5, lost, K-left)
    current = jnp.stack((left, left*S*_moment(f)), axis=-1)
    return current.reshape(KL.shape), f, heat.sum(1)


def carry(f, energy, moved, original=None):
    """Upwind fractions with a pressure invariant or an explicit K flux.

    original is the initial weighted partition for the RK average.
    """
    lo, hi = moved[:-1], moved[1:]
    kept = jnp.maximum(energy+jnp.minimum(lo, 0.)-jnp.maximum(hi, 0.), 0.)
    kept = kept.at[0].add(jnp.maximum(lo[0], 0.)).at[-1].add(jnp.maximum(-hi[-1], 0.))
    inside = moved[1:-1, :, None]
    x = kept[..., None]*f
    x = x.at[1:].add(jnp.maximum(inside, 0.)*f[:-1])
    x = x.at[:-1].add(jnp.maximum(-inside, 0.)*f[1:])
    if original is not None:
        x += original
    return _ratio(x, x.sum(-1, keepdims=True))


def mix(f, K, moved, explicit):
    """Carry each population's fractions only with its own energy flux."""
    if explicit:
        return carry(f, K, moved)
    # The implicit flux can pass more than the local inventory in one step.
    # Evaluate donor fractions at the end of that step.
    left, right = jnp.maximum(moved[:-1], 0.), jnp.maximum(-moved[1:], 0.)
    scale = K+left+right

    def pad(x):
        return jnp.pad(x.T, ((0, 0), (1, 1)))

    lo, hi = pad(_ratio(-left, scale)), pad(_ratio(-right, scale))
    rhs = jnp.pad((f*_ratio(K, scale)[..., None]).swapaxes(0, 1),
                  ((0, 0), (1, 1), (0, 0)))
    y = jax.lax.linalg.tridiagonal_solve(lo, jnp.ones_like(lo), hi, rhs)
    y = y[:, 1:-1, :].swapaxes(0, 1)
    return _ratio(y, y.sum(-1, keepdims=True))
