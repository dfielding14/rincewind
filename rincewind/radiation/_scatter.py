"""Ensemble transport of absorbed continuum photons in a spherical Poisson wind.

Clouds are uniform spheres internally, but points on the wind scale. Each new
free ray draws independent cloud encounters. Only resonance opacity is present.
"""

import numpy as np
from scipy.special import wofz


def profile(x, a):
    """Voigt profile H(a,x) with integral sqrt(pi)."""
    return wofz(x + 1j*a).real if a else np.exp(-x*x)


def dot(u, v):
    return np.einsum("ij,ij->i", u, v)


def unit(u):
    return u / np.sqrt(dot(u, u))[:, None]


def site(rng, n, chord, depth):
    """Absorption site inside a unit sphere. Input lengths are in cloud diameters."""
    perp = unit(np.cross(n, rng.normal(size=n.shape)))
    return np.sqrt(1.-chord**2)[:, None]*perp + (2*depth-chord)[:, None]*n


def first(rng, p, count):
    """Draw equal-weight first absorptions by rejection, conditional on removal.

    Proposal density is proportional to the geometric encounter rate times an
    envelope of 1-exp(-tau0 H x_chord). Reject photons shadowed by inner gas.
    """
    w = p.wind
    cap = np.minimum(1., w.tau)
    # For |x| >= 8, split the Voigt integral at |u| = |x|/2. The
    # Gaussian core contributes at most 4a/(sqrt(pi) x^2), the rest
    # at most exp(-x^2/4). Doppler tails at |x| > 8 are negligible.
    tail = w.tau*(4*w.a/np.sqrt(np.pi) + 64*np.exp(-16.)) if w.a else cap*0.
    cut = np.sqrt(np.maximum(np.maximum(64., 48.+np.log1p(w.tau)), tail))
    area = cap*cut + tail/cut
    cdf = np.cumsum(w.hits*area)
    norm = 2*w.b*cdf[-1]
    if (count < 2 or p.area <= 0. or not 0. < norm < np.inf
            or p.area/norm < 1.e-4 or count*norm/p.area > 50_000_000):
        raise ValueError("Inefficient absorption sampling. Check the pump band or reduce packets")
    collected, trials, m = [], 0, count
    limit = int(4*(count+100)*norm/p.area)
    while m:
        size = min(limit-trials, 65536, int(np.ceil(1.01*m*norm/p.area)))
        if size <= 0:
            raise RuntimeError("Absorption sampler stalled. Check the pump grid and band")
        c, j = np.unravel_index(np.searchsorted(cdf, rng.random(size)*cdf[-1], side="right"),
                                w.hits.shape)
        ix = c, j
        x = rng.uniform(-1., 1., size)
        bound = cap[ix].copy()
        wing = rng.random(size)*area[ix] > bound*cut[ix]
        x[wing] = 1./np.where(x[wing] == 0., 1., x[wing])
        x *= cut[ix]
        bound[wing] = tail[ix][wing]/x[wing]**2
        cloud_z = w.speed[ix] + rng.normal(0., w.sigma, size)
        # Positive x is blue in the comoving frame. Observer velocity is red-positive.
        v = -cloud_z - w.b*x
        chord = np.sqrt(rng.random(size))
        tau = w.tau[ix] * profile(x, w.a)
        loss = -np.expm1(-tau*chord)
        f = rng.random(size)
        accept = (v >= p.v[0]) & (v <= p.v[-1])
        accept &= rng.random(size)*bound < loss*p.transmission(j, f, v)
        ok = np.flatnonzero(accept)[:m]
        r = w.edges[j[ok]] + f[ok]*np.diff(w.edges)[j[ok]]
        depth = -np.log1p(-rng.random(len(ok))*loss[ok]) / tau[ok]
        collected.append(np.stack((r, cloud_z[ok], v[ok], chord[ok], depth, w.tau[ix][ok])))
        m -= len(ok)
        trials += size if m else ok[-1]+1
    r, z, v, chord, depth, tau = np.concatenate(collected, axis=1)
    n = np.zeros((count, 3))
    n[:, 2] = 1.
    cloud = rng.normal(0., w.sigma, n.shape)
    cloud[:, 2] = z
    # Inverse binomial estimate using continuous marks and interpolated transmission.
    A = norm*(count-1)/(trials-1)
    return r[:, None]*n, n, site(rng, n, chord, depth), cloud, tau, v, A


def atom_velocity(rng, x, a):
    """Parallel atomic velocity in Doppler units conditional on absorption.

    PDF proportional to exp(-u^2)/((x-u)^2+a^2). Use a truncated Cauchy
    envelope near resonance and a Gaussian envelope elsewhere.
    """
    if not a:
        return x
    # The Gaussian core falls to ~a at this detuning. Widen the
    # Lorentzian proposal beyond the core. Its width affects only cost.
    core = np.sqrt(max(1., -np.log(a)))
    out = np.empty_like(x)
    todo = np.arange(len(x))
    for _ in range(4096):
        if not todo.size:
            return out
        y = x[todo]
        d = np.maximum(.5/core, .75/core + (2./3)*(abs(y)-core))
        t = np.arctan(d/a)
        lo = np.maximum(abs(y)-d, 0.)
        lorentz = 2*t*np.exp(-lo**2)
        gauss = a*np.sqrt(np.pi)/(d*d + a*a)
        near = rng.random(len(y))*(lorentz+gauss) < lorentz
        u = rng.normal(0., 1/np.sqrt(2), len(y))
        u[near] = y[near]+a*np.tan(rng.uniform(-1., 1., near.sum())*t[near])
        prob = (abs(u-y) > d)*(d*d+a*a)/((u-y)**2+a*a)
        prob[near] = np.exp(lo[near]**2-u[near]**2)
        ok = rng.random(len(y)) < prob
        out[todo[ok]] = u[ok]
        todo = todo[~ok]
    raise RuntimeError("Could not sample conditional atomic velocities")


def to_boundary(pos, n, radius):
    """Path length inside a uniform sphere on a half-ray starting at pos."""
    z = dot(pos, n)
    perp = np.cross(pos, n)
    end = np.sqrt(np.maximum(radius**2 - dot(perp, perp), 0.))
    return np.clip(end-z, 0., 2*end)


def next_cloud(rng, w, ids, pos, n, loc, cloud, tau, v):
    """Advance escaped resonant packets to their next atomic absorption, if any.

    Integrate geometric encounter rate along the chord, measuring signed
    accumulated rate from the tangent. In this coordinate the next cloud is
    one unit-mean exponential increment away. Transparent hits are skipped.
    """
    rates = w.hits*(w.tau > 0.)/np.diff(w.edges)
    cell = np.flatnonzero(rates.sum(0) > 0.)
    total = rates.sum(0)[cell]
    fractions = np.cumsum(rates[:, cell], axis=0)/total
    fractions[-1] = 1.
    found = []
    block = max(1, min(512, 524288//max(len(cell), len(rates))))
    for start in range(0, len(ids), block):
        ix = ids[start:start+block]
        z = dot(pos[ix], n[ix])
        perp = np.cross(pos[ix], n[ix])
        b2 = dot(perp, perp)
        inner = np.sqrt(np.maximum(w.edges[cell]**2-b2[:, None], 0.))
        outer = np.sqrt(np.maximum(w.edges[cell+1]**2-b2[:, None], 0.))
        depth = np.sign(z)*(np.clip(abs(z[:, None])-inner, 0., outer-inner) @ total)
        cdf = np.cumsum((outer-inner)*total, axis=1)
        active = np.arange(len(ix))
        for _ in range(4096):
            depth[active] += rng.exponential(size=len(active))
            a = active[depth[active] < cdf[active, -1]]
            if not len(a):
                break
            i = ix[a]
            y = np.minimum(abs(depth[a]), np.nextafter(cdf[a, -1], 0.))
            j = np.sum(cdf[a] <= y[:, None], axis=1)
            height = outer[a, j] - (cdf[a, j]-y)/total[j]
            distance = np.copysign(height, depth[a])-z[a]
            here = pos[i]+distance[:, None]*n[i]
            cls = np.sum(fractions[:, j] <= rng.random(len(a)), axis=0)
            ind = cls, cell[j]
            u = unit(here)*w.speed[ind][:, None] + rng.normal(0., w.sigma, here.shape)
            chord = np.sqrt(rng.random(len(a)))
            t = w.tau[ind]*profile((v[i]+dot(u, n[i]))/w.b, w.a)
            step = rng.exponential(size=len(a))
            hit = step < t*chord
            k = i[hit]
            pos[k], cloud[k], tau[k] = here[hit], u[hit], w.tau[ind][hit]
            loc[k] = site(rng, n[k], chord[hit], step[hit]/t[hit])
            found.append(k)
            active = a[~hit]
        else:
            raise RuntimeError("Too many transparent cloud encounters along a single ray")
    return np.concatenate(found) if found else np.array([], int)


def sample(p, count, seed, *, mode="multiple", dust_radius=None, max_order=512):
    """Draw escaped packets. Impact is in kpc and v is relative to each line.

    Dust is a passive, smooth, purely absorbing gray sphere. For radial depth
    t, weight packets by exp(-t*extra) relative to the direct continuum.
    Fluorescent photons escape at line center in the atom frame.
    """
    rng = np.random.default_rng(seed)
    w = p.wind
    pos, n, loc, cloud, tau, v, mc_area = first(rng, p, count)
    order = np.zeros(count, dtype=int)
    star, extra = np.zeros(count, bool), np.zeros(count)
    ncloud = np.ones(count, dtype=int)
    ids = np.arange(count)
    for _ in range(max_order):
        if not ids.size:
            break
        order[ids] += 1
        ni, vel = n[ids], cloud[ids]
        no = unit(rng.normal(size=ni.shape))
        c = dot(ni, no)
        x = -(v[ids]+dot(vel, ni))/w.b
        u = atom_velocity(rng, x, w.a)
        # Same absorbing atom. Draw only the outgoing transverse projection.
        perp = np.sqrt(np.maximum(0., (1-c*c)/2))*rng.normal(size=len(ids))
        star[ids] = rng.random(len(ids)) < w.pair.p
        shift = np.where(star[ids], 0., x-u)
        v[ids] = -dot(vel, no)-w.b*(c*u+perp+shift)
        if dust_radius is not None:
            # Add the change in remaining path through the dust at each turn.
            before = to_boundary(pos[ids], ni, dust_radius)
            extra[ids] += (to_boundary(pos[ids], no, dust_radius)-before)/dust_radius
        n[ids] = no
        if mode == "single":
            ids = ids[:0]
            break
        i = ids[~star[ids]]
        # Draw the path to the next atom, in units of the current cloud radius.
        t = .5*tau[i]*profile((v[i]+dot(cloud[i], n[i]))/w.b, w.a)
        step = rng.exponential(size=len(i))
        hit = step < t*to_boundary(loc[i], n[i], 1.)
        ids = i[hit]
        loc[ids] += (step[hit]/t[hit])[:, None]*n[ids]
        if mode == "multiple":
            more = next_cloud(rng, w, i[~hit], pos, n, loc, cloud, tau, v)
            ncloud[more] += 1
            ids = np.concatenate((ids, more))
    if ids.size:
        raise RuntimeError(f"{ids.size} packets still trapped at max_order={max_order}")
    if np.min(extra) < -1.e-9:
        raise ArithmeticError("A broken ray is shorter than the direct path")
    return dict(v=v, star=star, impact=np.linalg.norm(np.cross(pos, n), axis=1),
                order=order, ncloud=ncloud, area=mc_area, extra=np.maximum(0., extra))
